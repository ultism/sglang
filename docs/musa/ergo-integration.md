# Ergo on MUSA — 集成状态

分支：`feat/ergo-musa-integration`（基于上游 `main`）。

## 目标

在原生支持 MUSA 的 SGLang 上跑通 Amazon Ergo（MXFP4）的 PD 混合部署；
136/137 双机 16×MTT S5000。单机 8 卡装不下 MXFP4（约 82.5 GiB/卡），
所以并行形态必须是双机 TP16/EP16（Ergo 要求 `ep_size == tp_size`）。

## 已完成

- `configs/ergo.py` 与 `all_configs` / `_CONFIG_REGISTRY` 注册；
  `ErgoConfig` 默认值与真实 config.json 对齐。
- `models/ergo_musa.py` 模型骨架：
  - GQA 64/8、head_dim 128、SWA 511 / 每 4 层全局注意力；
  - 非门控 ReLU² 路由专家（W13 N=4096/K=8192、W2 N=8192/K=4096）；
  - 共享专家、首层 dense、sigmoid topk + correction bias、FP32 残差
    与 ErgoResidual blend；
  - `reference` 专家后端（仅限小配置正确性测试）与 `w4a8` 生产后端
    接口分离，避免误把整模型反量化到 BF16。
- `tools/ergo/repack_mxfp4.py`：官方 MXFP4 → W4A8 布局的**无损重排**
  （FP4 字节不变，UE8M0 scale 精确转 FP32）。已在 136 上对
  experts 0-3、全部 63 层验证：FP4 字节一致、scale 逐位一致、无
  0xFF NaN scale；样本输出在 `/tmp/opencode/ergo_sample`。
- 模型加载与残差语义已按真实 checkpoint 对齐：
  - QKV 按 q/k/v 分片加载，`gate_kernel` 与 shared expert 权重转置；
  - `expert_output_norm.scale` 全量复制、使用时按 EP rank 取本地段；
  - attention/FFN 分支都先过 `post_*_norm` 再进 ErgoResidual；
  - residual 系数用上游数值稳定公式；
  - CPU stub 测试覆盖全部官方权重名、转置/EP 形状和 block 归一化顺序。
- 融合算子在独立仓库 `zizhou-kernel-musa` 的
  `feat/ergo-fused-kernels` 分支：非门控 ReLU²+MXFP8 量化、路由
  RMSNorm+加权归并；136/137 正确性与 decode 形状（1–128）通过，
  MUSA Graph 重放 10 次逐位一致。

## 待接入

1. **W4A8 专家前向**：torch 原生算子已就绪
   （`python/sglang/kernels/csrc/ergo_musa/`，`TORCH_LIBRARY`，无
   pybind，`torch.ops.ergo_musa.*`）：
   - `quant_mxfp8` / `relu2_mxfp8`（含动态行数版本）、
     `route_rmsnorm_weighted_sum`、`w4a8_grouped_m16_n64`，以及设备侧
     `route_layout` / `build_tasks` / `scatter_rows` / `gather_routes`。
   - `ergo_musa_layout.py` 已改成全设备侧布局与任务构造，**无 host
     同步**；整条 W4A8 专家路径已通过独立参考对拍（max_abs 1 BF16 ULP）
     和 MUSA Graph 捕获/重放 10 次逐位一致。prefill 按 512 token 分块
     限制工作区，分块前后逐位一致，分块 Graph 重放也逐位一致。
   - `ErgoRoutedExperts(backend="w4a8")` 已接代码，按 EP rank 取本地专家
     权重与 norm scale。当前 EP>1 走 correctness-first all-reduce：
     每 rank 对全部 token 算本地专家后归并，保证语义正确；后续再替换为
     MUSA DeepEP dispatch/combine。待办：按 prefill 大 T 评估固定任务网格
     的开销。
2. **注意力后端**：Ergo 是 GQA + 混合 SWA/全局，不是 MLA/DSA。
   需要在原生 MUSA FA 后端上验证 `RadixAttention` 的 hybrid layer
   配置与 KV pool；QK-norm/RoPE 先走通用路径，FP8 KV 可后置。
3. **非专家权重与 BF16 路径**：attention wqkv/wo、shared expert、
   首层 dense、router、lm_head 复用已有 BF16 GEMM；确认 FP32
   residual/RMSNorm 语义不被降级。
4. **权重加载器**：按官方 checkpoint 名对齐（无 `model.` 前缀），
   路由权重按 EP rank 切片，gate/router_bias 全量复制；attention
   wqkv 走 QKVParallelLinear 的 fused shard loader。
5. **PD 混合调度与整模验证**：prefill/decode 混跑、整模型 graph
   capture、KV 容量/长上下文、精度对拍、TTFT/TPOT/吞吐。
   DSpark 为可选路径。

## 构建与环境注意

- 运行时基线用上游 `main` 的 `docker/musa.Dockerfile`（Python 3.12 +
  torch/torch_musa 2.13 + MUSA 5.2），不是 Harbor 里的旧 H3 定制镜像。
  Jenkins job `sglang-musa-main-image`（`vnet-cpu-135`）复用 BuildKit
  的 apt/pip 缓存和独立 layer cache；旧的 H3 layer cache 只读复用，
  不覆盖。
- 已构建镜像：
  `172.31.0.140:8080/library/sglang-musa:main-507aad966b38-musa52-py312-torch2.13`
  （digest `sha256:2302debef68fa528af7f33018e8fe4bb28bb9b29e57ba4ffacd71cdd7d241163`）。
  136 上已验证：`ErgoConfig` 真实配置加载、`ErgoForCausalLM` 注册、
  torch 原生算子库加载、W4A8 模型封装与直接调用逐位一致。
- 本仓库是最新上游 main；运行时需要与其匹配的 `sgl_kernel`。
  现有 GLM 镜像自带的 `sgl_kernel` 与之不完全匹配，导入全模型前需要
  在新容器里装齐依赖，不能拿 GLM 补丁环境直接当验证环境。
- 大体积权重转换只能在远端机器/容器内进行；本地只保留脚本、文档和
  小型摘要。
