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
     和 MUSA Graph 捕获/重放 10 次逐位一致。
   - 待办：把 `ErgoRoutedExperts(backend="w4a8")` 接到这条路径（已接
     代码），按 EP rank 组织本地专家权重；与 MUSA DeepEP 的
     dispatch/combine 对接；按 prefill 大 T 评估固定任务网格的开销。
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

## 环境注意

- 本仓库是最新上游 main；运行时需要与其匹配的 `sgl_kernel`。
  现有 GLM 镜像自带的 `sgl_kernel` 与之不完全匹配，导入全模型前需要
  在新容器里装齐依赖，不能拿 GLM 补丁环境直接当验证环境。
- 大体积权重转换只能在远端机器/容器内进行；本地只保留脚本、文档和
  小型摘要。
