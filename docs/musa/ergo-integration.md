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
- **双机 tiny 端到端已跑通**：138/139、16×MTT S5000、
  TP16/EP16（每 rank 1 个本地专家），模型为 1 层、16 专家、vocab 1024
  的 `/mnt/share/user/lizizhou/ergo-tiny`。completion、chat、
  16/128/1024/1900 token 输入和 4 并发均通过；默认 decode graph
  `bs=[1,2,4]` 在两个节点均捕获成功，生成结果正常。
  “hello world”在 graph 关闭/开启下输出逐 token 一致。首次出现的
  prefill 形状可能触发约 50–60 s 的 JIT/初始化；同一形状重复请求
  约 0.07 s，完整回归中 16/128/1024/1900 token 请求均约 0.2 s，
  4 并发约 0.25 s。不能把首次 JIT 时间当成稳态性能。
- 为跑通 tiny 服务补齐了两个运行时问题：
  - MUSA capability 3.1 不再套用 CUDA `sm_80` 的 MXFP4 配置门禁；
  - W4A8 专家路径显式接收 FP32 激活，避免 BF16 输入触发算子 dtype
    断言。
- **完整模型双机端到端已跑通**：136/137、16×MTT S5000、
  TP16/EP16、上下文 8192，直接加载 `/mnt/share/models/Ergo` 官方
  MXFP4 权重。权重加载约 99 s，KV cache 分配约 1.3 s；16 个 rank
  的 decode graph `bs=[1,2,4,8]` 均捕获成功。真实权重 completion
  与 chat 均正常，例如 “The capital of France is” 续写
  “Paris. The capital of France is Paris.”。
- 完整模型还通过了 8 并发、4096/8000 token 长输入和混合负载测试：
  在一条请求持续 decode 时插入 8000 token prefill 与两个短请求，
  三类请求均成功；日志中 prefill 发生在 `#running-req: 1` 时，
  decode batch 显示 `musa graph: True`。首次出现的新 prefill 形状
  仍可能触发 JIT（本轮 4096 token 冷请求约 141 s），同形状热请求
  明显缩短（8000 token 约 2 s）。

## 剩余工作

1. **W4A8 专家前向优化**：torch 原生算子已就绪并接入模型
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
     的开销，并接入 DeepEP。
2. **精度与性能验收**：完整模型的功能链路、长上下文和混合负载已通过，
   但还未做整模型 logits/reference 对拍、TTFT/TPOT/吞吐基线和
   长时间稳定性测试。当前吞吐是 correctness-first 路径的数据，
   不能当最终性能。
3. **后续优化**：MUSA DeepEP 替换 EP all-reduce、prefill graph、
   FP8 KV、DSpark 和固定任务网格/大 T 开销评估。DSpark 为可选路径。

## 当前运行现场

- 138/139 复用了本机 vLLM 容器的宿主机驱动挂载和网络环境：
  `libmusa.so.1` / `libmtml.so` 挂到 `/opt/host-driver`，
  `LD_LIBRARY_PATH=/opt/host-driver:...`，
  `MCCL_IB_GID_INDEX=3`、
  `MCCL_IB_HCA=mlx5_1,mlx5_2,mlx5_4,mlx5_5,mlx5_8,mlx5_9`、
  `MCCL_SOCKET_IFNAME=bond0`、`GLOO_SOCKET_IFNAME=bond0`、
  `TORCH_MUSA_ARCH_LIST=31`、`MATE_MUSA_ARCH_LIST=3.1`。
  这样跨机 Gloo/MCCL 可以直接初始化，不需要停掉现有 vLLM 容器。
- tiny 启动脚本为 `/tmp/opencode/start_ergo_tiny.sh`，容器入口为
  `/tmp/opencode/run_ergo_tiny_container.sh`，端口 30000 只在 rank 0
  提供 HTTP。验证脚本已纳入仓库 `tools/ergo/tiny_e2e_test.py`
  （可用 `ERGO_BASE_URL` / `ERGO_MODEL` 覆盖默认地址和模型名）。
- 136/137 已停止原有 GLM 容器（保留容器、未删除），并复用上述
  138/139 验证过的宿主机驱动和 MCCL/Gloo 环境启动完整模型。
  旧容器的 MCCL `unhandled system error` 根因是缺少
  `/opt/host-driver` 挂载、`MCCL_IB_GID_INDEX=3` 和 Gloo 配置；
  补齐后 16 个 rank 一次完成并行初始化。
- 完整模型容器为 `ergo-full-136` / `ergo-full-137`，HTTP 入口
  `172.31.0.136:30000`，模型名 `ergo`；启动脚本分别为
  `/tmp/opencode/start_ergo_server.sh` 和
  `/tmp/opencode/run_ergo_full_container.sh`。
- 完整模型验证脚本已纳入仓库：
  `tools/ergo/full_smoke_test.py`（completion/chat）、
  `tools/ergo/full_stress_test.py`（8 并发、4096/8000 token）、
  `tools/ergo/mixed_workload_test.py`（decode 期间插入长 prefill
  和短请求）。三者均支持 `ERGO_BASE_URL` / `ERGO_MODEL`。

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
