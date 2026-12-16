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

## 2026-12-11 追加：token-sharded Reduce-Scatter 与 MUSA LPLB

- Prefill A2A EP 已从“AllReduce 后切片 + AllGather”改为 token-sharded
  数据流：attention 前 AllGather 完整序列，`wo` 后 Reduce-Scatter；
  dense/shared MLP 与 routed MoE 都保持 token shard；DeepEP combine 后
  不再 AllGather。等长分片走 FP32 `reduce_scatter_tensor`，非整除长度
  暂用 AllReduce+slice 保证正确性（MUSA 变长 reduce-scatter 会挂）。
- 138/139 上用逐层路由统计验证了 EP 负载不均：原实现每层最慢 W4A8
  合计约 28.38 s，17 slots/rank 的 `deepseek` EPLB 布局仿真约 11.15 s。
  RS + 该布局已跑通，8K salted case 约 16.5 s（旧路径约 33.8 s）。
- LPLB 求解器新增原生 MUSA C++/MUTLASS backend：
  `python/sglang/kernels/csrc/lplb_musa/`（`TORCH_LIBRARY`，无 pybind）
  与 `python/sglang/kernels/ops/lplb/musa_solver.py`。接口与 CUDA/NPU
  一致：`prep_lp_inputs`、`solve_ipm`、`extract_log2phy_prob`、
  `dispatch_probability`，无 CUDA JIT、无 TileLang、无 torch fallback。
  IPM 使用单 CTA 256 线程；Cholesky 块并行、三角求解 warp 归约；
  常见 NC/NV 形状用模板实例化，prep/post 并行且 `phy_prob` 放全局
  workspace。早期 TileLang 版在大尺寸 `T.Parallel` 上触发 MUSA 编译器
  内存膨胀，已弃用。
- 求解器已对拍 SGLang 的 torch LPLB reference：4 专家小形状概率误差
  约 `2e-5` 以内；256 专家/272 物理槽/16 EP 的真实布局抽样误差约
  `3e-5`（随机压力 case 最大约 `5.7e-4`，与 LU reference 的分解差异）。
  `dispatch_probability` 对相同随机数逐项一致。原生 MUSA 版真实布局
  单次 `prep+IPM+post` 约 0.9 ms。测试位于
  `test/registered/musa/test_lplb_musa.py`。
- Ergo 已接入 SGLang EPLB metadata 的 physical dispatch（static/dynamic/lp）：
  TopK 输出的 physical expert id 不再被自定义 map 二次映射；decode
  all-reduce 路径按 physical id 选本地专家。空 token rank 在 LP 模式下
  仍参与 solver all-reduce。该路径尚未在双机服务上做端到端复测。
- 138/139 当前服务仍使用环境变量自定义 map：
  `SGLANG_ERGO_EPLB_MAP=/overlay/eplb_map_slots17_deepseek.json`，
  并带 `SGLANG_ERGO_BLOCK_PROFILE=1` 和 `SGLANG_ERGO_DEBUG_DEEPEP=1`；
  正式复测前需清掉 debug 环境。

### LP 动态调度端到端验证

138/139 已用以下关键参数启动 LP 版本：

```bash
--moe-a2a-backend deepep
--disable-attn-tp-gather
--ep-num-redundant-experts 16
--init-expert-location /overlay/eplb_map17_sglang.json
--ep-dispatch-algorithm lp
```

其中 `--moe-a2a-backend deepep` 是 LP 的上游门禁要求；
`--disable-attn-tp-gather` 避免 decode graph 按 TP16 对齐后把
`max_running_requests=8` 的捕获桶全部过滤掉。Ergo 自己管理
attention/SP 的 gather，不依赖上游 gathered buffer。

验证结果：

- `full_smoke_test.py` 与 `full_stress_test.py` 全部通过；8 并发、
  4096/8000 token、decode 均正常。
- 独立 salt 的冷 8K prefill（1 token 输出）约 16.2 s；冷 80K
  prefill 约 187.6 s；8K prefill + 128 token decode 约 100.9 s。
- 服务进程当前只保留 `SGLANG_ERGO_A2A_TOKEN_SHARD=1`、
  `SGLANG_ERGO_SP_RS_FP32=1`、`SGLANG_ERGO_EP_BACKEND=deepep`、
  `SGLANG_ERGO_EXPERT_BACKEND=w4a8`，无 block-profile/debug 环境变量。
- 启动脚本与通用 EPLB map 位于
  `/tmp/opencode/start_ergo_lplb_full138_server.sh`、
  `/tmp/opencode/run_ergo_lplb_full_container.sh` 和
  `/tmp/opencode/ergo-deepep-full-overlay/eplb_map17_sglang.json`。

### 原生 MUSA/MUTLASS LPLB 复测

TileLang 版虽然数值正确，但 MUSA 编译器对大尺寸并行/动态 shared-memory
索引存在病态编译，且串行 post 有明显开销。最终实现已改为
`python/sglang/kernels/csrc/lplb_musa/` 下的原生 MUSA C++ 扩展：

- `TORCH_LIBRARY(lplb_musa)`，Python 侧通过 `torch.ops.lplb_musa.*`
  调用；无 pybind、无 TileLang、无 torch fallback。
- 使用 MUTLASS 工具链和 `mutlass::fast_max` / `mutlass::ceil_div`；
  小矩阵 Cholesky/三角求解按 LPLB 形状定制，不硬套大 GEMM 模板。
- IPM 对常见 `NC=22..32, NV=NC+18` 做模板实例化，其他形状保留动态
  kernel。真实 padded 形状 `prep+IPM+post` 约 0.9 ms。
- 构建：`python/sglang/kernels/csrc/lplb_musa/build.sh`，产物
  `python/sglang/kernels/sglang_lplb_musa_ops.cpython-*.so`。

138/139 已切到原生版本并复测通过：

- `full_smoke_test.py`、`full_stress_test.py` 全部通过；8 并发从
  TileLang 版的约 19.0 s 降到约 15.3 s。
- 独立 salt 的 8K prefill + 128 token decode 从约 100.9 s 降到约
  80.4 s；冷 80K prefill 约 184.6 s。
- 服务进程当前无 TileLang 依赖、无 block-profile/debug 环境变量。

### W4A8 小 M decode / pair-M 内核优化

在不改权重格式、不增加显存占用的前提下，优化了 M16/N64 与 pair-M
两条 W4A8 路径：

- `w4a8_grouped_m16_n64.cuh`：每个 packed 字节包含两个相邻 K 元素，
  改为只读取一次并同时写回两个 FP8 值，避免重复 load/解码；
  E2M1→E4M3 改为位精确的整数映射，替代每元素 16 项表查找。
- `w4a8_grouped_m16_pair_m.cuh`：同步使用上述成对解码。
- `ergo_ops.mu` 的两个 `TORCH_LIBRARY` 入口改为直接 launch kernel。
  原先套一层 host launch helper 时，MUSA graph replay 会漏掉写入
  （decode 输出为 0，prefill 形状甚至可能非法访存）；直接 launch 后
  `tokens=1..512` 的 eager/graph 对拍全部为 0。
- decode 任务表上界按 top-k 不重复专家的性质从
  `ceil(tokens*topk/16)` 改为 `ceil(tokens/16)`，避免无意义的哨兵 CTA。

138 上隔离 W4A8 完整路径（17 个本地专家、hidden 8192、intermediate
4096、随机 packed 权重）的实测：

| tokens | 优化前 | 优化后 |
| --- | --- | --- |
| 1 | 7.01 ms | 4.79 ms |
| 8 | 13.57 ms | 8.71 ms |
| 16 | 13.83 ms | 8.93 ms |
| 512（pair-M） | 125.3 ms | 81.9 ms |

其中 `tokens<128` 走 M16/N64，`tokens>=128` 走 pair-M；两者输出
逐位一致。图回放测试覆盖 `1/2/4/8/16/33/88/127/128/256/512`，
`diff=0` 且 NaN 分布一致。

曾评估“一次性解包 FP8 权重缓存”：单 kernel 可快约 1.45×，但 63 层、
每 rank 17 个本地专家时，额外 FP8 副本约需 **72 GB/rank**，不可部署；
该方案已回退，保留 FP4 在线解码。

### 138/139 双机端到端复测

使用同一套 `ergo-deepep-full` 启动脚本，在 138/139 上以双机
TP16/EP16、FP8 KV、1M context、LP 动态调度启动完整服务；kernel
source 与 `ergo_musa_layout.py` 来自本次优化版本。两节点均成功捕获
`bs=[1,2,4,8]` decode graph。

结果：

- `tools/ergo/full_smoke_test.py`：completion/chat 全部通过。
- `tools/ergo/full_stress_test.py`：8 并发短请求全部通过，单请求约
  **11.74 s**（此前原生 LPLB 版本约 15.3 s）；4096/8000 token
  长上下文用例通过。
- `tools/ergo/mixed_workload_test.py`：decode 期间插入 8K prefill 和
  两个短请求，全部通过；其中 8K prefill 约 **3.78 s**。
- 冷 8K prefill + 1 token：约 **10.34 s**，`cached_tokens=0`。
- 冷 8K prefill + 128 token decode：约 **58.71 s**，
  `cached_tokens=0`；此前记录约 80.4 s，约 **1.37×**。
- 单请求 256 token decode：约 **97.2 s**（2.63 token/s）。
- 8 并发、每请求 128 token decode：墙钟约 **56.44 s**，1024 个
  completion token 聚合约 **18.14 token/s**。

上述冷长请求使用独立随机 token 序列并设置 `ignore_eos=true`，避免
radix cache 命中和提前停止；服务日志未出现运行时 error/timeout。

### decode 二阶段：LP 旁路、精确 router GEMM 与 K-split W4A8

在上一轮 W4A8 成对解码基础上，继续针对真实 decode profile 优化。
优化前 138/139 上单请求约 2.63 token/s，8 并发聚合约 18.14 token/s。

**1. decode 静态专家映射，绕过 LPLB 求解**

LP 动态调度每个 MoE 层都要做一次 count all-reduce，再运行 IPM 求解。
对 decode 小 batch，直接从 `logical_to_all_physical_map[:, 0]` 构造
rank-invariant 的静态 physical map；prefill 仍走 LP。该映射只改变物理
副本，逻辑专家权重一致，确定性输出不变。

- 环境变量：`SGLANG_ERGO_DECODE_STATIC_LP_BYPASS`（默认 1）。
- 作用范围：`SGLANG_ERGO_DECODE_STATIC_LP_BYPASS_TOKENS`（默认 8）。
- bs=1 时省掉每层 LP count all-reduce 和 IPM/prep/post/dispatch。

**2. 位精确的小 M router GEMM**

原 router 使用 `hidden.float() @ gate_kernel.float().t()`，MUSA 上落到
128×128 FP32 SGEMM；decode M=1 时几乎整块计算被浪费，同时每层还要把
BF16 gate 转成 FP32。

新增 `router_gemm.cuh`：

- 一个 CTA 负责一个 expert row，BF16 权重合并加载到 shared memory。
- 每个 token 一个线程，按 K 顺序累加，结果与原 FP32 GEMM **逐位一致**。
- 不使用 BF16 tensor-core 近似，避免改变 top-k 路由和生成结果。
- `tokens<=16` 启用，其他形状回退原路径。

**3. W4A8 K-split decode kernel**

单个活跃专家的 W13 只有 64 个 CTA、K 向串行 256 轮，延迟高。新增
`w4a8_grouped_m16_n64_ksplit.cuh`：

- 每个 CTA 计算连续 K 区间，partial 写入独立 plane，再归并。
- W13 在 `tokens<=2` 用 8 split，其余 decode 用 4 split；W2 用 4 split。
- 归并只处理 `counts[expert]` 有效行，partial 无需清零，也不读取无效行。
- `tokens<=16` 启用；prefill 仍走 pair-M。
- 隔离单专家 W13：约 **1.44 ms → 0.26 ms**；W2：约 **0.74 ms → 0.27 ms**。

同时验证并否决了 dual-N64、SIMT GEMV、活跃专家压缩和 BF16 EP
all-reduce：前三者更慢或收益不稳定，BF16 all-reduce 在最终版本上反而
使 8 并发聚合从 29.86 降到 28.96 token/s，因此保留 FP32 all-reduce。

### 最终 decode 端到端结果

138/139 双机 TP16/EP16、FP8 KV、1M context：

| 指标 | 优化前 | 最终 |
| --- | --- | --- |
| 单请求 decode | 2.63 token/s | **5.61 token/s** |
| 8 并发、各 128 token 聚合 | 18.14 token/s | **29.86 token/s** |
| 冷 8K prefill + 128 decode | 约 80.4 s | **33.39 s** |
| `full_stress_test.py` 8 并发短请求 | 约 15.3 s | **7.57 s** |

确定性 completion/chat 输出与优化前一致；smoke、stress、mixed workload
全部通过。冷长请求使用独立随机 token 序列并设置 `ignore_eos=true`，
`cached_tokens=0`。

### decode 三阶段：DeepEP low-latency dispatch/combine，移除 EP all-reduce

上一阶段的 5.61 token/s 仍走 correctness-first 的 FP32 EP all-reduce。
本阶段把 decode 的 MoE 通信替换为 DeepEP low-latency dispatch/combine，
并保持 prefill 可用。

**运行时约束与踩坑**

- MUSA DeepEP 的 normal internode dispatch 不能在
  `low_latency_mode=True` 的 buffer 上运行：无论 QP=17 还是 20，
  normal notify/dispatch 都会非法访存；同一进程再创建第二个 Buffer
  也会在 `nvshmem_rank == internode::init(...)` 断言失败。因此不能
  “normal prefill 一个 buffer、low-latency decode 另一个 buffer”，
  也不能在 low-latency buffer 上直接跑 normal prefill。
- low-latency 的 `num_qps_per_rank` 必须等于本地专家数
  `num_experts / world = 272 / 16 = 17`。QP=20 会非法访存或挂死。
  `allow_nvlink_for_low_latency_mode=True` 可让节点内走 MTLink/P2P、
  跨节点走 RDMA；16-rank 隔离测试中 dispatch+combine 从约
  1.31 ms/层降到约 0.74 ms/层。
- low-latency buffer 只需 RDMA 分配，`num_nvl_bytes=0`；按
  `max(decode_tokens, prefill_tokens)` 计算
  `get_low_latency_rdma_size_hint`。当前 prefill 分块 128 token/rank，
  buffer 约 2.14 GiB。
- 全 False mask 的 MUSA 布尔索引会卡死/触发 MUDNN 异常；compact 路径
  改为固定形状 gather/scatter kernel，或至少用
  `nonzero + index_select` 并处理零有效行。compact 容量必须按
  `world × tokens × topk` 计算，不能只按本 rank 的 token 数。
- 首次 compact/W4A8 形状可能触发约 3 s 的 kernel 加载/JIT；稳态计时
  必须排除首轮。容器 cache 已从 `/tmp/ergo_full_cache` 迁到持久目录
  `/home/ubuntu/ergo_cache:/root/.cache`。

**最终数据流**

- Prefill：token-sharded low-latency dispatch/combine，按
  `SGLANG_ERGO_DEEPEP_PREFILL_MAX_TOKENS=128` 分块。本地专家用
  fixed-shape compact gather/scatter + pair-M W4A8，避免对
  `[17, 2048, 8192]` 全量 padding 计算；空 compact 行直接返回。
- Decode：token-sharded low-latency dispatch/combine。每个 EP rank
  只 source `ceil(tokens/world)` 个 token（当前 decode batch ≤8，
  即每 rank 1 个），combine 后 all-gather 恢复完整 batch。这样避免
  16 个 rank 重复 dispatch 同一 batch 造成的 16× 专家计算。
  本地专家走 masked packed W4A8（只计算 `counts[e]` 有效行）+ K-split。
- Decode graph 捕获 `bs=[1,2,4,8]`，graph 内含 LL dispatch/combine、
  masked W4A8 和 all-gather；graph 重放与 eager 输出逐位一致。
  由于 token-sharded 后 packed 槽位从 128 降到 16，decode graph
  显存从约 0.86 GB 降到约 0.23 GB。

**138/139 端到端结果**

| 指标 | 结果 |
| --- | --- |
| 单请求 64-token decode | **5.20 token/s**（TTFT 约 1.45 s） |
| 8 并发、各 128 token | **28.65 token/s** 聚合，墙钟 35.75 s |
| 冷 8K prefill + 128 decode | **39.39 s**，`cached_tokens=0` |
| `full_stress_test.py` 8 并发短请求 | 8.94 s，全部通过 |
| `full_stress_test.py` 4096/8000 token | 10.30 s / 9.16 s，全部通过 |
| `mixed_workload_test.py` | 8K prefill 约 3.18 s，全部通过 |

与上一阶段 FP32 EP all-reduce 的 5.61 token/s、29.86 token/s 相比，
单请求和 8 并发聚合分别保留约 93% 和 96% 的吞吐，同时 EP all-reduce
已完全移除。smoke、stress、mixed workload 全部通过；服务日志无
运行时 error/timeout。

曾尝试 compact 布局的 K-split 归并（按 compact offsets 归并 partial），
但 decode 实测约 9.8 ms/层，慢于 masked packed 路径的约 7.9 ms/层；
该实验代码已移除，保留 masked K-split。

### Shared expert 放置修正：默认复制，大 MLP 显式 TP

原实现把 shared expert 硬编码成 `attn_tp` 的 Column/RowParallel，
与 DeepEP/A2A 的集成方式不一致：decode 每层多一次 TP16 all-reduce，
prefill 又做了一次 AG + ReduceScatter。SGLang 的 DeepSeek 和 K3
默认都把 shared expert 放在 `replicated`；K3 只在显式配置
`--shared-experts-tp-size` 时才切分。

Ergo 的 shared expert 也是大 MLP：每层 `up + down` 为
`2 × 8192 × 8192 = 134M` 参数，和 K3 的 `3 × 7168 × 6144 = 132M`
同量级。因此改为与 K3 相同的策略：

- 默认复制，EP rank 直接算本地 token shard，无 TP 通信；
- 显式 `--shared-experts-tp-size N` 时使用 `shared_experts_tp` 子组；
- token-sharded prefill 只在子组内 AG + ReduceScatter，保证归并的是
  同一批 token；decode 在子组内 all-reduce；
- `--shared-experts-tp-size` 的模型白名单加入 `ErgoForCausalLM`。

全复制虽然省通信，但 63 层 shared 权重每 rank 约 16.9 GB，直接挤占
1M KV cache：

| Shared expert 配置 | `--mem-fraction-static` | KV pool |
| --- | --- | --- |
| 全复制 | 0.85 | 59,200 tokens |
| 全复制 | 0.92 | 418,624 tokens |
| TP4 | 0.90 | 1,078,976 tokens |
| **TP4** | **0.85** | **823,040 tokens** |

TP4 时每 rank shared 权重约 4.2 GB。最终采用 0.85 配置、
`--context-length 800000`：KV pool 为 823,040 tokens，满足 700K
以上上下文目标，同时保留约 11.3 GB 激活/运行时余量；若必须跑满
1M，可提高到 0.90，但余量会降到约 7.4 GB。138/139 上 smoke、
stress 和 8K 长输入全部通过；单请求 64-token decode 5.10 token/s，
8 并发各 128 token 聚合 33.88 token/s，墙钟 30.22 s。

700K 以上冷请求也已验收：720,000 token prompt、`max_new_tokens=1`、
`cached_tokens=0`，curl 端到端 1,644 s（服务端 e2e 1,640.7 s），
返回 `prompt_tokens=720000`、`completion_tokens=1`。该测试使用
`--context-length 1048576`；最终 800K 配置的 KV pool 更大，容量
不受影响。

### LL dispatch/combine 隔离分析：主要是等 rank，不是搬数据

利用已有 dump 做了单算子复放：`topk_rs` / `topk_ar` 是 513-token
真实 prefill 的 topk，配合 `eplb_map_slots17_deepseek.json` 还原
physical expert id；16 rank 直接调用 low-latency dispatch/combine，
本地专家用零输出占位，分别测试 bs=1/8、layer 1/18/63 和均匀路由
对照。原始 tensor 均留在远端。

纯 kernel 时间很短：

| 模式 | Dispatch | Combine |
| --- | --- | --- |
| bs=1，真实/均匀路由 | 约 0.18–0.20 ms | 约 0.25–0.30 ms |
| bs=8，真实/均匀路由 | 约 0.18–0.22 ms | 约 0.30–0.35 ms |

真实路由与均匀路由的 combine 时间接近，说明 combine kernel 本身
对专家冷热不敏感。完整 decode trace 中 combine 平均约 0.80 ms/层，
rank0 在 bs=1/8 下分别约 0.99/1.18 ms/层；也就是说每层约
0.5–0.8 ms 是在等其他 rank。dispatch 在 rank0 基本等于纯 kernel，
但部分 rank 会到约 0.48 ms/层，也存在等待。

按层对齐 16 rank 的 W4A8 与 combine 时间，相关系数为 **-0.664**，
拟合关系约为 `combine_ms = 1.117 - 1.026 × w4a8_ms`：本地专家算得
越多的 rank，combine 等得越少，呈典型 barrier 特征。根因是整网
rank 到达偏差，不是 combine 的归并算法。

已有 topk 还显示真实路由不均：257 个 token 的半 batch 中，layer18
只用到 113 个专家，最热专家 246 条 route、均值 18.2；layer63 只用到
62 个专家，最热 249 条、均值 33.2。按 EPLB map 还原后，目的 rank
路由量 max/mean 分别约 2.9× 和 3.4–3.5×。这会放大本地 W4A8 与
dispatch 的到达偏差，但单独复放证明 combine 本身不是计算瓶颈。

因此后续优先级是：均衡专家/目的 rank 负载、降低 graph replay 的
rank 启动偏差，再把 shared expert 通过 `async_finish` 与 combine
重叠；不要先改 combine kernel。

### Decode 副本分散 A/B：默认不启用

实现了可选的 `SGLANG_ERGO_DECODE_REPLICA_SPREAD`：decode 绕过 LP
求解器，在 `partial_logical_to_all_physical_map` 内按
`(position + logical_expert) % num_valid` 确定性选副本。该 map 已按
rank 折叠成本地/同节点优先，能保留 EPLB 的本地性。

第一版曾使用全局 `replica_slots`，会把 token 发到远端副本，破坏
本地性；该版本已废弃。修正后的离线 decode 8-token 组目的 rank
max/mean 如下（primary → spread）：

| 层 | primary | spread |
| --- | --- | --- |
| 1 | 2.28 | 2.19 |
| 2 | 2.24 | 2.07 |
| 3 | 2.21 | 2.03 |
| 18 | 2.80 | 2.77 |
| 63 | 3.47 | **2.24** |

只有热专家最集中的 layer63 改善明显，其余层收益很小。端到端 A/B
也没有稳定收益：

| 配置 | 单请求 64-token decode | 8 并发各 128 token 聚合 |
| --- | --- | --- |
| primary | 5.04 token/s | 33.57 token/s |
| spread | 5.01 token/s | 33.40 token/s |

trace 中 rank0 combine 也没有下降：bs=1 为 62.27 → 62.57 ms/token，
bs=8 为 74.56 → 77.59 ms/token。结论是静态 hash 分散不足以改善
decode 关键路径，因此该选项**默认关闭**，保留给后续不同 EPLB map
或负载感知 rebalance 实验；不能把它当成已生效的优化。

### Shared expert 与 LL combine 重叠：MUSA 当前不可行

尝试了两种把 shared expert 藏进 LL combine 等待时间的方式，均未通过
运行时验证，代码已回退：

1. DeepEP `low_latency_combine(async_finish=True)` 返回 event，主流先算
   shared expert 再 `event.current_stream_wait()`：decode graph capture
   挂死。
2. 参照 K3 的 side-stream 写法，shared expert 在独立 MUSA stream 上计算，
   主流继续 dispatch/combine，最后 `wait_stream`：decode graph capture
   同样挂死；关闭 decode/prefill CUDA graph 后，eager 模式又触发
   scheduler watchdog（300 s）。

因此当前 MUSA DeepEP/MCCL 组合下不做 shared/combine 重叠，保留串行
路径。后续若重试，需要先解决 MUSA graph capture 下的跨 stream 集合通信
和 event 等待问题，而不是只改模型代码。

### 零碎算子融合：默认只启用逐位一致路径

按 trace 中的 Elementwise/Cast/Fill/Index 做了以下融合：

- `quant_mxfp8_*_bf16`：量化直接读 BF16，去掉
  `packed_hidden.reshape(...).float()` 的 FP32 物化；
- `relu2_mxfp8_*_noact`：不再写诊断用的 `activated_out`；
- `route_rmsnorm_normalize_packed_bf16`：归一化直接写 BF16，省掉
  FP32 buffer 和最后的 cast；
- `residual_blend`：两次乘加合成一个 kernel，并用显式
  `__fmul_rn`/`__fadd_rn` 保持与原 PyTorch 表达式逐位一致；
- `relu2_bf16`：shared/dense 的 ReLU² 直接 BF16 输入输出。

上述五项均通过逐位对拍；在 static EPLB 配置下，融合前后的输出 token
和 logprob 也完全一致。RMSNorm 融合（`SGLANG_ERGO_FUSE_RMSNORM`）因
归约顺序与 `torch.mean` 不同，单元素最大差异约 `2e-6`，会放大成
logprob/文本漂移，因此**默认关闭**；其余融合由
`SGLANG_ERGO_FUSE_ELEMENTWISE=1` 默认启用。

138/139 同口径 A/B（TP4、800K、LP）：

| 指标 | 融合前 | 逐位融合后 |
| --- | --- | --- |
| 单请求 64-token decode | 5.09 token/s | **5.13 token/s** |
| 8 并发各 128 token 聚合 | 33.95 token/s | **34.24 token/s** |
| `full_stress_test.py` 8 并发短请求 | 约 9.12 s | **8.17 s** |
| smoke completion / chat | 4.26 / 5.89 s | **4.18 / 5.19 s** |

可选 RMSNorm 融合单独测试单请求约 5.22 token/s，但 8 并发没有稳定
收益且有数值漂移，不作为默认路径。

### 多请求 verify 与 combine 均衡（2026-12-13）

**多请求 verify 已打通。** 之前的挂死根因不是 W4A8，而是 MUSA
DeepEP low-latency buffer 不能在调用间把
`num_max_dispatch_tokens_per_rank` 调小：bs=2 用 capacity 2 后，再回到
bs=1 的 capacity 1 会挂死。现在 target verify 的 bs=1–4 全部走
decode low-latency，并通过 graph runner 的 `load_batch` 在 graph 外
按需 `clean_low_latency_buffer`：bs=1 用 capacity 1，bs=2/3/4 分别用
capacity 2/2/3；prefill 仍用 128。捕获和回放均验证通过，普通非投机
decode 仍保持原 capacity 1。

| 并发（2065-token 真实 prompt，各 64 token） | capacity 2、bs=4 回退 prefill | **graph 外切换 capacity，bs=1–4 decode LL** |
| --- | --- | --- |
| 2 并发聚合 | 15.17 token/s | **约 18 token/s** |
| 4 并发聚合 | 22.53 token/s | **约 35 token/s** |

早期固定 capacity 4 的方案会让 bs=1 慢约 11%；改成 graph 外清理后，
bs=1 冷请求 64 token 约 9.98 s，基本恢复到原来的 9.47 s。并发
结果受前缀缓存和请求同时结束时间影响，表中为同口径热缓存轮次；
接受率/接受长度保持约 90% / 8.0。

**combine 均衡做了三组 A/B，结论如下：**

1. **副本分散无效**：现有 EPLB 只有 16 个冗余物理专家，绝大多数
   逻辑专家仍只有一份，`SGLANG_ERGO_DECODE_REPLICA_SPREAD=1/2`
   都没有收益。mode 2 按专家做 round-robin，也只是把同一份负载
   换个位置。
2. **均匀 W4A8 任务数更慢**：`SGLANG_ERGO_W4A8_UNIFORM_TASKS=1`
   让每 rank 都算满 M tile，虽然到达 combine 更齐，但额外计算
   远大于 barrier 收益；bs=1 长 prompt 从约 10.5 s 退化到 23.7 s，
   默认关闭。
3. **离线 EPLB 重排有小幅收益，但不作为默认**：新增
   `tools/ergo/rebalance_eplb.py`，可按原始 token 数或 padded M16
   tile 数做 greedy 物理专家重排。用真实长 prompt 采样负载生成的
   tile-aware map，长 prompt 64 token 约 9.94 s（旧 map 约 10.52 s），
   4 并发约 36.4 token/s（旧 map 约 35.3），随机 1024-token 输入
   约 13.42 s（旧 map 约 13.74 s）；但短 prompt 有约 3% 波动。
   因此保留生成器，默认仍使用原 map，避免对单一 workload 过拟合。

负载采样方法：设置 `SGLANG_ERGO_LOAD_RECORD_DIR`（可选
`SGLANG_ERGO_LOAD_RECORD_INTERVAL`），在 decode/TARGET_VERIFY 前向
中按逻辑专家累计 token 数；然后运行 `tools/ergo/rebalance_eplb.py`。
采样有 host 同步，只用于离线分析。

当前 combine 仍占 verify 约 1/4–1/3。剩余 skew 不只来自专家
负载，dispatch 和 shared-expert/attention all-reduce 也有明显
r rank 差异；下一步应做在线 EPLB 或通信/计算重叠，而不是继续
调副本选择。

### 当前遗留

- 完整 1M 冷请求的 prefill 曾在服务端跑完（约 43 分钟），但不是
  当前目标；800K 配置若需跑满 1M，要提高静态显存配额。
- DSpark 已完成 FP8 target KV + BF16 draft KV 的端到端生成、
  target/draft CUDA graph 和 trace 验证；bs=1–4 均走 decode
  low-latency verify。800K 配置下的 720K 冷请求和 logits 对拍已完成
  （见文末）。动态 EPLB rebalance 尚未接入，离线重排工具已提供但
  默认不启用。

### DSpark 端到端验证与 profile（2026-12-12）

验证配置：138/139、TP16/EP16、target FP8 KV、draft BF16 KV、
`--context-length 8192`、DeepEP low-latency、static EPLB/LP、shared
expert TP4；target verify 与 draft graph 均开启。启动脚本和 overlay
在 `/tmp/opencode/start_ergo_dspark_graph_server.sh`、
`/tmp/opencode/ergo-deepep-full-overlay`，容器内 cache 挂到
`/home/ubuntu/ergo_dspark_cache`。

本轮修复了三个问题：

1. **draft embedding dtype**：target 的 `tok_embeddings` 是 FP32，而
   draft 层是 BF16。`DFlashDraftModel.forward` 优先调用
   `forward_embed`，后者按 decoder-layer norm 的 dtype 转 embedding；
   不能看 `fc.weight`，因为 `fc` 可能仍保留 FP32。
2. **target verify graph 的 scheduler metadata**：MUSA FA3 的
   target-verify graph 之前把 `max_seq_len_k` 留在默认值 0，scheduler
   plan 实际按 1 个 KV token 构造，短上下文能碰巧工作、长上下文输出
   错误。现在 capture/replay 都用 `max_kv_len` 静态上界，graph 与
   eager DSpark 输出一致。
3. **单请求 verify 走 decode low-latency**：9-token verify 窗口不再按
   128-token prefill 粒度 dispatch；bs=1 时复用 decode LL 路径并绕过
   LP 求解器。多请求（每 rank 超过 1 个 verify token）暂时仍走
   prefill 路径。

功能结果（greedy、FP8 target KV）：

| 用例 | 非投机基线 | DSpark | 接受率 / 接受长度 |
| --- | --- | --- | --- |
| 短 prompt，64 token | 13.59 s | **6.45 s** | 29.6% / 3.37 |
| 2065-token 真实长 prompt，64 token | 20.26 s | **9.47 s** | **90.6% / 8.0** |
| 随机 1024-token 输入，64 token | 17.37 s | **13.14 s** | 14.5% / 2.06 |

短 prompt 与真实长 prompt 的端到端加速约 **2.1×**。长 prompt 的
DSpark 输出能连续续写原文；随机 token 输入只用于压力/健壮性，
不代表 draft 的真实接受率。

同配置 trace（真实长 prompt、accept length 8.0；profiler 会拉长
墙钟，但单步 kernel 时间可用于归因）：

| 阶段 | 墙钟/步 | 主要 GPU 时间 |
| --- | --- | --- |
| target verify | **298.9 ms** | LL combine 77.5、W4A8 66.9、BF16 AllReduce 51.5、Elementwise 22.4、Router GEMM 16.5、LL dispatch 12.0、AllGather 8.6、Attention 3.5 ms |
| draft | **7.69 ms** | BF16 AllReduce 3.34、FP32 AllReduce 1.24、BF16 GEMM 1.48、Attention 0.21 ms |

verify 的 GPU busy 约 94%。当前主要矛盾已经不是 attention，而是
LL combine 的 barrier 等待、W4A8 小 tile 效率和 shared-expert TP
all-reduce。

负结果与边界：

- 多请求 verify 直接套 decode LL 会在 `num_tokens_per_rank > 1` 的
  padding 路径挂死/触发 watchdog，因此当前只对 bs=1 启用；bs=2/4
  仍可运行，但走 prefill verify，聚合吞吐分别约 2.23 / 4.81 token/s。
- `SGLANG_ERGO_W4A8_PACKED_COMPACT_MIN_ROUTES=128` 会让小 verify
  走 compact，实测更慢且改变接受率，默认保持 256；
  `SGLANG_ERGO_DECODE_REPLICA_SPREAD=1` 对 DSpark 无收益，默认关闭。
- 投机 verify 一次并行算 9 个 token，attention/MoE 的归约顺序与
  单 token decode 不完全相同。greedy 首 token logprob 与非投机一致，
  后续 top 候选接近，但长文本可能走出不同轨迹；若要求逐 token
  一致，需要继续做 target verify logits 的 reference 对拍，而不能
  只看接受率。

下一步优化建议：

1. graph 外 capacity 清理已落地，但 clean 仍有约 0.5–1 ms 的
   切换成本。可以按 batch size 缓存 graph/capacity 组合，减少
   bs 频繁变化时的清理次数。
2. combine barrier 的下一刀应放在 dispatch/all-reduce skew，而不是
   副本选择：评估在线 EPLB（按 tile 负载迁移物理专家）或
   shared-expert/attention all-reduce 的通信域与算法。
3. 继续压 verify 的 W4A8 与 shared-expert all-reduce：评估 verify
   形状的 K-split/tile 参数，以及 shared TP4 all-reduce 与 routed
   计算的串行必要性。draft 的 7.7 ms 里约 4.6 ms 是集合通信，也值得
   单独看 draft TP/通信域。
4. 800K/720K 验收、logits 对拍和 DSpark 典型 W4A8 shape 首轮
   调优已完成；后续重点转为重复长稳、shared-expert all-reduce
   归因，以及多请求下的路由分布采样。

### 800K DSpark 验收与 logits 对拍（2026-12-13）

**显存配置**：非投机基线仍用 `--mem-fraction-static 0.85`，KV pool
823,040 tokens。DSpark 同时持有 target FP8 KV 和 draft BF16 KV，
0.85 时 KV pool 只有 603,776 tokens，720K 请求会被拒绝；因此
DSpark 改为 0.90，KV pool 825,216 tokens，graph 后余量约
7.59 GB。两条路径均为 `--context-length 800000`。

**720K 冷请求**（重复真实文本构造，cache flush 后执行）：

| 配置 | prompt / completion | 墙钟 | 接受率 / 接受长度 |
| --- | --- | --- | --- |
| 非投机基线，0.85 | 720,000 / 1 | 1,914.96 s | — |
| DSpark，0.90 | 720,000 / 64 | 1,922.29 s | **100% / 9.14**，7 次 verify |

DSpark 的 64-token decode 相对基线 1-token 请求的增量约 7.33 s，
折算约 **8.74 token/s**。这里的接受率来自重复真实文本，只用于
长上下文链路和容量验收，不代表随机流量的 draft 接受率。

**capacity 切换压力**：`bs=1,2,4,2,1,4` 循环，1024-token 独立
前缀、每请求 16 token。0.85 配置跑 2 轮（12 批）、0.90 配置跑
1 轮（6 批），共 18 批全部完成，无挂死；bs=1/2/4 均保持 decode
low-latency verify。

**生产 graph logits 对拍**：同一组 input IDs 分别请求非投机和
DSpark，greedy、返回 top-5 logprobs；只比较两者实际生成 token
的公共前缀，避免把 draft 轨迹分叉当成 target 数值错误。六个用例
的首 token logprob 全部完全一致。

| 用例 | 公共前缀 | 公共 token 平均/最大 abs Δ | top-5 重合 | top-1 一致 |
| --- | --- | --- | --- | --- |
| short | 21 | 0.0369 / 0.1401 | 95.2% | 95.2% |
| count | **64，完全一致** | 0.0026 / 0.0380 | 94.7% | **100%** |
| repeat | **64，完全一致** | 0.0034 / 0.1341 | 85.6% | **100%** |
| code | 15 | 0.0099 / 0.0534 | 100% | **100%** |
| real-2065 | 1 | 0 / 0 | 100% | 100% |
| random-1024 | 1 | 0 / 0 | 100% | 100% |

real/random 只比较到首 token，后续 draft 轨迹与非投机不同；这是
投机解码的正常分叉，不能据此判定 target verify 错误。计数和重复
文本两组完整 64 token 一致，说明生产 graph 下 verify 的数值偏差
主要表现为小 logprob 扰动和近值排序变化，未观察到系统性 top-1
偏移。

另做了一次关 graph 的强制序列诊断：9-token verify 与单 token
decode 的 top-1 在 7/9 行一致，另外两行是 BF16 lm_head 近值/同值
候选的排序交换；该路径关闭了生产 graph，不作为最终验收口径。

**一次偶发 watchdog**：首次 720K DSpark 复测曾在 prefill 中触发
300 s watchdog，栈停在 shared-expert TP4 all-gather。相同生产
配置随后复测成功，逐 chunk 同步的诊断版本也成功；因此暂记为偶发
集合通信卡顿，根因未定，长稳仍需重复跑，不能把单次通过当成完全
排除。相关请求超时已从 1800 s 放宽到 7200 s，720K 冷预填充约
32 分钟，原 30 分钟客户端超时会先断开。

复现脚本：`tools/ergo/validate_dspark_800k.py`（capture / compare /
long / switch 四个子命令）。

### DSpark 典型 W4A8 shape 调优（2026-12-13）

固定的是 DeepEP packed 槽位，真正参与计算的每专家有效行数
`counts[e]` 随 draft token 路由变化。按 EP16、top-k=8、17 个本地
专家、hidden 8192、MoE intermediate 4096，DSpark verify 的固定形状
与原路径如下：

| verify bs | verify tokens | capacity | packed 形状 | `max_routes` | 原路径 |
| --- | --- | --- | --- | --- | --- |
| 1 | 9 | 1 | `[17,16,8192]` | 128 | packed K-split，W13=8 / W2=4 |
| 2 | 18 | 4 | `[17,64,8192]` | 256 | compact，K-split 关闭 |
| 3 | 27 | 4 | `[17,64,8192]` | 256 | compact，K-split 关闭 |
| 4 | 36 | 4 | `[17,64,8192]` | 384 | compact，K-split 关闭 |

新增 `tools/ergo/bench_w4a8_shapes.py`，用生产形状合成权重，覆盖
`empty / uniform / one_each / random / hot / single_hot / dense_one`
七种路由分布，分别测 packed/compact、W13/W2 split 和数值一致性。
合成权重只用于计时，端到端正确性仍由真实模型验证。

**隔离结果**：bs=2–4 改为 packed K-split（W13=16、W2=8）后，
相对原 compact 无 K-split 路径，常见分布约 **1.7–2.3×**，单专家
热点约 **3.5–4.3×**；空路由会慢约 0.2 ms，但绝对值低于 0.7 ms。
进一步扩展到 W13∈{8,16,32}、W2∈{4,8,16,32} 复核，bs=2–4
的聚合最优仍是 16/8，32 路拆分没有继续收益。bs=1 保留原 8/4 不变。

曾尝试把 bs=1 也改成 16/8：隔离算子只快约 4–9%，但真实 2065-token
prompt 的接受率从 90.6% 降到 5.3%，墙钟从约 10.5 s 退化到 20.4 s。
因此**否决 bs=1 的 split 改动**；bs=1 的最终输出和 logprob 对拍
与改前一致。

生产默认值：

- `SGLANG_ERGO_W4A8_PACKED_COMPACT_MIN_ROUTES`：256 → **512**，
  让 bs=2–4 留在 packed 路径；prefill 的大 `max_routes` 仍走 compact。
- packed 且 `max_rows<=32`：W13=8、W2=4（保持原行为）。
- packed 且 `max_rows>32`：W13=**16**、W2=**8**。
- compact 路径也补齐了 K-split/W13/W2 参数，默认仍关闭，供后续
  按真实路由分布继续 A/B。

**真实模型端到端 A/B**（2065-token 共享 prompt、每请求 64 token、
同环境重启对照）：

| 并发 | 原 compact 路径 | packed K-split | 聚合吞吐变化 |
| --- | --- | --- | --- |
| 2 | 约 5.25 token/s | **约 6.06 token/s** | **+15%** |
| 4 | 约 6.54 token/s | **约 7.67 token/s** | **+17%** |

这组 A/B 每轮都执行了 `flush_cache`，而且 real48 并发中出现了
低接受率请求；它反映的是**冷启动 + straggler 口径**，不能当作
稳态多并发上限。后续冷/热分离矩阵见文末。

capacity 切换压力复测中，bs=2 墙钟约 8.44/9.44 s 降到
6.77/7.14 s，bs=4 约 15.61/13.27 s 降到 12.96/11.99 s；
本轮 6 批切换无挂死；连同此前 18 批，capacity 切换压力共
24 批通过。多请求下不同 split/batch 形状仍可能因数值近值
排序走出不同生成轨迹，接受率要按请求分别看，不能只用单请求
接受率外推。

### 多并发吞吐口径：combine 与 straggler（2026-12-13）

多并发出现个位数聚合吞吐时，不能直接归因于 combine。按此前的
bs=1 verify profile：target verify 约 298.9 ms/步，其中 LL combine
77.5 ms（约 26%）、W4A8 66.9 ms、BF16 AllReduce 51.5 ms。即使把
combine 全部消掉，verify 也最多约 **1.35×**，解释不了数倍到十倍的
吞吐差异。

真正需要分开看的是：

1. **冷/热缓存**：每轮 `flush_cache` 都会把 prefill 算进吞吐；
   同一 prompt 后续轮次命中前缀缓存后，吞吐会明显上升。
2. **接受率 straggler**：同一 prompt 的并发请求也可能因 BF16 近值
   排序走出不同轨迹。一个请求接受长度从 8.0 掉到 2.0–2.37，需要
   约 3.4–4× 的 verify 轮数；batch 同步推进时，其他请求会被它拖住。
3. **combine 含 barrier 等待**：隔离纯 combine 约 0.25–0.35 ms/层，
   真实 trace 约 0.8–1.18 ms/层，差值主要是等 W4A8/dispatch/all-reduce
   的慢 rank，不是搬数据本身。

用 `tools/ergo/dspark_concurrency_matrix.py` 做冷/热分离复测
（每 prompt 只在首轮前 flush，之后保留前缀缓存；每请求 64 token）：

| prompt | 并发 | 第 0 轮 | 后续热轮聚合吞吐 | 热轮接受长度 |
| --- | --- | --- | --- | --- |
| real48，2065 tokens | 2 | 5.70 token/s，出现 2.37 接受长度 | **21.57 / 28.72 token/s** | 8.0 / 8.0 |
| real48，2065 tokens | 4 | 43.38 token/s | **43.99 / 44.01 token/s** | 8.0、8.0、8.0、5.82 |
| count，38 tokens | 2 | 22.50 token/s | **30.83–30.89 token/s** | 9.14 |
| count，38 tokens | 4 | 55.69 token/s | **55.27–55.28 token/s** | 9.14 |
| repeat，81 tokens | 2 | 21.11 token/s | **31.48–31.53 token/s** | 9.14 |
| repeat，81 tokens | 4 | 58.38 token/s | **58.14–58.27 token/s** | 9.14 |

因此，**稳态多并发本身不是个位数**；此前的个位数是冷启动和
低接受率请求共同造成的。后续优化顺序应是：

- 报告性能时必须同时给冷/热状态、每请求接受长度和聚合吞吐，
  不能只给一个并发数字。
- combine 优化仍值得做，但重点是 rank 间负载均衡和等待归因；
  单靠改 combine kernel 的收益上限约 26%。
- 对 real48 这类会分叉的请求，继续查 BF16 近值排序和批次形状
  敏感性；否则调度上最好避免让低接受率长请求长期拖住整批。

### 继续压缩 verify：router 上限与量化 block 合并（2026-12-13）

**多请求 router 回退修复。** bs=2/3/4 的 verify 分别是 18/27/36
token，但精确 `router_gemm_shared` 原先限制 `tokens<=16`，导致
这些形状回退到 FP32 `torch.matmul`。bs=4 profile 中，回退路径
约 73 ms/步；精确 router 本身在 bs=1 只有 16.5 ms/步。

现在 router kernel 与模型侧上限都扩到 256 token，累加顺序不变。
18/27/36/64/72/128/256 token 与 FP32 reference 全部逐位一致；
18–128 token 单次约 0.26–0.27 ms。bs=4 的 verify 墙钟从约
441 ms 降到约 402 ms，router 项恢复为约 17.2 ms/步。

**量化 kernel 合并 K32 group。** 原量化 kernel 每个 K32 group
启动一个 32-thread block，8192 宽一行要 256 个 block。改为一个
256-thread CTA 处理 8 个 group，grid 减少 8 倍；每个 group 的
absmax、scale 和 FP8 转换顺序不变。packed 稀疏路径也更快，
G=16 复测略差，保留 G=8。

- 量化 scale 与 q 字节均逐位一致；G=16 相对 G=8 退化，已回退。
- bs=4：W13 input quant 11.69 → **6.38 ms/步**，W2 ReLU²+quant
  6.10 → **3.38 ms/步**；verify 墙钟 402 → **394.7 ms**。
- prefill 同样受益；2065-token 单请求 64 token 从约 10.52 s 降到
  **8.82 s**，输出与 logprob 对拍指标不变。

稳态并发矩阵（每 prompt 只在首轮前 flush，每请求 64 token）：

| prompt | 并发 | 优化前热轮 | router+量化优化后热轮 |
| --- | --- | --- | --- |
| real48 | 2 | 28.72 token/s | **33.01 token/s** |
| real48 | 4 | 44.01 token/s | **48.85 token/s** |
| count | 2 | 30.83 token/s | **35.48 token/s** |
| count | 4 | 55.27 token/s | **62.56 token/s** |
| repeat | 2 | 31.48 token/s | **36.10 token/s** |
| repeat | 4 | 58.27 token/s | **66.14 token/s** |

当前 bs=4 verify 剩余大头：W4A8 GEMM 132 ms、LL combine 82 ms、
BF16 AllReduce 58 ms、Elementwise 24 ms、LL dispatch 21 ms、
Router GEMM 17 ms、AllGather 11 ms。下一步按收益排序：

1. **融合 K-split reduce**：W13 归并已融进 ReLU²+量化、W2 归并已
   融进 RMSNorm，消除了独立归并 kernel 和 FP32 中间写回；详见下节。
2. **combine/rank 均衡**：combine 约 21% 且主要含等待；需要在线或
   周期性负载均衡，而不是继续改归并算法。
3. **AllReduce 等待归因**：58 ms 中有实际通信，也有前几层 rank
   到达偏斜；先区分 attention `wo` 与 shared TP4，再决定通信域或
   融合策略。简单前置 barrier 实测无收益，不保留。
4. **Elementwise/RMSNorm**：约 24 ms，主要是 PyTorch RMSNorm 的
   多 kernel 路径。现有 fused RMSNorm 有数值漂移且此前 8 并发收益
   不稳，若重试必须重新做过 logits/接受率验收。
5. **draft 通信**：bs=4 draft 约 10–14 ms/步，其中 BF16/FP32
   AllReduce 占大头；相对 verify 仍小，排在后面。

### AllReduce 归因与 shared TP 负结果（2026-12-14）

把 bs=4 的 BF16 AllReduce 拆开后，来源是每层两次：

- attention `wo`：TP16；
- MLP down：dense 层或 shared expert，当前也都走 TP16。

合计 128 次/verify。前 3 个 layer-pair 约占 20 ms，主要是 graph
replay 启动后的 rank 到达偏斜；其余约 30–38 ms 是小消息 all-reduce
的延迟。前置 barrier 实测没有收益，已回退。

shared expert 还发现一个实现细节：`RowParallelLinear` 对非 `"tp"`
的 `parallel_group` 最终调用 `tensor_model_parallel_all_reduce()`，
而它固定使用全局 TP 组。因此 `--shared-experts-tp-size 4` 在 decode
中实际仍是 TP16 all-reduce。各 shared-TP 组持有相同分区时，TP16
会得到 TP4 组结果的 4 倍；实测范数比 **3.9999**。后面的 RMSNorm
基本消除了这个尺度差异，所以输出仍能保持正常。

尝试过直接改成 TP4 组内 all-reduce，并补回 4× 尺度以维持原数值。
虽然通信范围从跨节点 TP16 降到节点内 TP4，但归约顺序变化仍会改变
近值 logits：real48 的接受率从 90.6% 降到约 17–18%，64 token 墙钟
从约 8.8 s 退化到约 13–14 s。**该改法已否决并回退。**

因此 AllReduce 不是简单的“把 TP16 改成 TP4”：draft 对原归约顺序
形成的数值轨迹很敏感。后续若再动这里，必须同时做 target/draft
一致性或接受率验收，不能只看通信耗时。

### K-split 归并融合（2026-12-14）

第一优先级已落地：把 W13/W2 的 K-split 归并与后处理融合，保留
原 split 循环的 FP32 求和顺序和后续逐元素算术。

- **W13**：`relu2_mxfp8_ksplit_packed` 直接从 partial plane 按
  split 顺序归并，再执行 ReLU²、K32 absmax、scale 和 FP8 量化；
  不再写 `w13_out`，也不再单独启动 reduce kernel。
- **W2**：`route_rmsnorm_normalize_ksplit_packed_bf16` 直接从
  partial plane 归并，再按原 RMSNorm 的行内归约顺序归一化并写
  BF16；不再写 `w2_out`，也不再单独启动 reduce kernel。
- `w4a8_grouped_m16_n64_ksplit` 增加 `skip_reduce` 参数；非融合
  路径仍保留原独立归并。

**逐位验证**：`tools/ergo/test_fused_ksplit.py` 在 max_rows=16/64、
empty/uniform/random/hot/dense 五种路由分布、对应 W13/W2 split
组合下，比较融合路径与原“独立归并 + 量化/RMSNorm”路径，最终
BF16 输出全部 `torch.equal`，max_diff=0。

**性能**：隔离 W4A8 路径上，融合相对独立归并通常快约 0–3%，
个别稀疏形状约 1.08×；空路由 max_rows=64 约 1.48×。端到端收益
较小但稳定，且不改变输出：

| prompt | 并发 | 融合前热轮 | 融合后热轮 |
| --- | --- | --- | --- |
| real48 | 2 | 33.01 token/s | **33.79 token/s** |
| real48 | 4 | 48.85 token/s | **49.94 token/s** |
| count | 2 | 35.48 token/s | **36.32 token/s** |
| count | 4 | 62.56 token/s | **63.83 token/s** |
| repeat | 2 | 36.10 token/s | **36.85 token/s** |
| repeat | 4 | 66.14 token/s | **67.89 token/s** |

六组 capture 的公共前缀 logprob 对拍指标与融合前完全一致。

### verify capacity 自适应与 combine 负结果（2026-12-14）

第二优先级先压缩 verify 的固定 capacity。此前 bs=2/3/4 统一按每
rank 4 个 token 预留，实际每 rank 分别只有 2/2/3 个 token。现在
`verify_low_latency_capacity()` 默认按
`ceil(total_tokens / 16)` 取 capacity；graph runner 仍在 capture/replay
外按需清理共享 low-latency buffer。需要复现实验时可设
`SGLANG_ERGO_VERIFY_FIXED_CAPACITY=4` 恢复旧下限，默认值为 0。

| verify batch | 每 rank token | 旧 capacity | 新 capacity | packed max_rows |
| --- | --- | --- | --- | --- |
| bs=1 | 1 | 1 | 1 | 16 |
| bs=2 | 2 | 4 | **2** | **32** |
| bs=3 | 2 | 4 | **2** | **32** |
| bs=4 | 3 | 4 | **3** | **48** |

同时把 packed W4A8 默认 split 的阈值从 `max_rows <= 32` 改为
`<= 16`，使 bs=2/3/4 继续使用原来的 W13/W2 split 16/8，bs=1 继续
使用 8/4。也就是说，这次只缩小实际槽位，不改变各档 K-split 策略。

**收益来源**：缩小 packed 槽位、量化行数和部分 task grid。需要明确
的是，DeepEP combine 的发送量由 layout 中真实 `num_tokens_to_send`
决定，capacity 不是实际 RDMA 字节数；因此不能把这次收益解释成
“combine 通信量减半”。同口径 bs=4 冷请求 profile 中：

| 指标 | 固定 capacity 4 | 自适应 capacity | 变化 |
| --- | --- | --- | --- |
| verify wall | 400.303 ms | **399.456 ms** | -0.847 ms |
| W4A8 GEMM | 132.424 ms | **131.122 ms** | -1.302 ms |
| W13 input quant | 6.655 ms | **5.192 ms** | -1.463 ms |
| W2 ReLU²+quant | 3.508 ms | **2.858 ms** | -0.650 ms |
| LL combine（含等待） | 81.707 ms | 84.377 ms | +2.670 ms |
| BF16 AllReduce（含等待） | 58.668 ms | 60.740 ms | +2.072 ms |

combine/AllReduce 的波动属于跨 rank 等待，未观察到随 capacity 缩小
而下降；端到端收益主要来自 W4A8/量化和并发调度。

最终热态矩阵（每请求 64 token，round 2）：

| prompt | 并发 | 第一优先级后 | 第二优先级 capacity 后 |
| --- | --- | --- | --- |
| real48 | 2 | 33.79 token/s | **34.77 token/s** |
| real48 | 4 | 49.94 token/s | **50.59 token/s** |
| count | 2 | 36.32 token/s | **37.16 token/s** |
| count | 4 | 63.83 token/s | **64.72 token/s** |
| repeat | 2 | 36.85 token/s | **37.71 token/s** |
| repeat | 4 | 67.89 token/s | **68.86 token/s** |

六组 capture 的公共前缀 logprob 对拍指标与上一版完全一致；各请求
接受长度不变。bs=1/2/4 切换两轮共 12 批全部完成。

**combine/rank 方向本轮两个负结果：**

1. `SGLANG_ERGO_DECODE_REPLICA_SPREAD=2`：按专家轮转到冗余副本后，
   bs=4 冷请求 profile 的 W4A8 从 132.4 ms 降到 123.3 ms，但 LL
   combine 从 81.7 ms 增至 95.7 ms，Elementwise 也增加；热态矩阵
   real48 2/4 并发降到 33.47/49.38 token/s。现有冗余副本集中且
   跨 rank 等待更大，已回退。
2. shared expert 与 DeepEP combine/dispatch 的 async overlap：两种
   版本都能完成 graph capture/replay，smoke 和接受率正常，但热态
   矩阵基本持平或略慢，未形成稳定收益；相关代码已移除，不保留
   额外 stream/event 复杂度。

因此第二优先级保留 capacity 自适应；combine 仍需在线负载均衡或
更底层的通信聚合，不能靠调 capacity 或简单副本轮转解决。

### 四机 TP32 / EP32 / Attn-DP4 设计（2026-12-14）

32 卡拓扑定为 **TP32 / EP32 / Attn-DP4**：136/137/138/139 各 8 卡，
每个 attention-DP 组正好落在单机 8 卡内，attention TP 从跨两机的 16
降到节点内 8；MoE 仍跨四机做 EP32。EPLB map 从 272 槽改为 288 槽
（每 rank 9 个本地专家）。256 槽无冗余版本作为对照保留；272 不能被
32 整除，不能直接沿用。

DP 下不能继续按全 TP 组切 token，否则会把四个 DP 组的请求混在一起：

- attention、residual、dense FFN 只在本 DP 组的 `attn_tp_group` 内做
  all-gather / reduce-scatter；
- prefill 的 token-sharded 数据流也限制在 `attn_tp_group`，DeepEP
  dispatch 跨 EP32 路由到专家，combine 回到源 rank，即回到原 DP 组；
- decode 的 low-latency dispatch 同样只在 `attn_tp_group` 内分片，
  combine 后只在该组 all-gather，不做跨 DP 的 all-gather；
- 空闲 DP 组仍参与 EP collective，用 `-1` padding 路由，避免其他
  rank 等待；LP 求解器的空 rank 路径也保留。

DP 组之间可能一组在 prefill、另一组在 decode 或 idle。MoE A2A
collective 跨 EP32，若按本地 `forward_mode` 选 DeepEP 模式或决定是否
调用 LP 求解器，会直接死锁。因此 scheduler 的 MLP sync all-gather
新增始终有效的 `moe_global_forward_mode`（不改 TBO-only 的
`global_forward_mode`）：混合 prefill/decode 时统一为 EXTEND，decode/idle
rank 也进入 prefill dispatcher；prefill 的 LL dispatch/combine 次数、
`max_tokens_per_rank` 和 LP solver 调用都按 DP-wide 最大 token 数对齐。
decode/idle rank 的完整本地 batch 在 `attn_tp_group` 内分片送入 EP，
combine 后只 gather 本 DP 的真实 token，避免按 prefill 容量做大 all-gather。

**shared expert 采用纯 SP**：每卡保留完整 shared 权重，只计算本地
token 分片。这里的 SP 与 vLLM Kimi-K3 的默认 SP 语义一致；
`VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT=1` 才是进一步切分 shared 权重
（对应本实现的 `--shared-experts-tp-size > 1`），不是纯 SP。

纯 SP 的显存账可以成立：shared TP4 → 纯 SP 增加约 12.7 GB/卡；
EP16 → EP32、本地专家 17 → 9 个减少约 17 GB/卡，净减少约 4 GB/卡。
decode 新增 `SGLANG_ERGO_DECODE_SHARED_SP=1`：本地 token 分片计算
shared expert，最后只在 attention-TP 组内 all-gather 恢复 residual
布局；TP1 时没有 shared TP all-reduce。`SGLANG_ERGO_DECODE_SHARED_SP=0`
保留旧路径供 A/B。

EPLB map 由 `tools/ergo/build_eplb_map.py` 从历史路由计数生成，输出
只保留 `physical_to_logical_map`（`init_expert_location` 会把其他
顶层 key 当成 kwargs）。第 0 层 dense 占位行必须保留，保证 MoE
layer N 读取 map 第 N 行。DSpark DP 的 A2A 白名单新增 Ergo 的
`deepep`。

DP 下 `--max-running-requests` 是全局值，req pool 再按 DP 切分。若每
DP 的请求槽位数小于 attention-TP 对齐宽度，decode graph 的
`capture_bs` 会被过滤为空。32 卡配置使用
`--max-running-requests 32`，即每 DP 8 个请求，和 attn-tp 8 对齐；
同时把 `SGLANG_ERGO_DEEPEP_DECODE_MAX_TOKENS` 和
`SGLANG_ERGO_DECODE_STATIC_LP_BYPASS_TOKENS` 提到 32，避免较大
batch 落回 all-reduce EP。

四机 bring-up、logits/接受率对拍、800K 与冷/热性能结果见后续章节。

### 四机 DP4 正确性修复与当前基线（2026-12-15）

本轮定位并修复了两个独立的 DP4 正确性问题：

1. **MUSA group all-reduce 的非确定性。** `VocabParallelEmbedding`、
   `RowParallelLinear(use_dp_attention_reduce=True)` 以及 token
   all-gather/reduce-scatter 不能走默认的 `attn_tp_group.all_reduce` /
   `all_gather`。同一请求重复执行时 embedding 输出会变，继而污染所有
   后续层。Ergo 现在显式使用 direct c10d：
   - `VocabParallelEmbedding(..., direct_all_reduce=True)`；
   - `RowParallelLinear(..., direct_all_reduce=True)`（attention `wo`、
     dense `down`）；
   - token gather/scatter 与 DeepEP combine 后的 gather 也统一用
     `torch.distributed.all_gather_into_tensor` /
     `reduce_scatter_tensor`，非整除分片回退到 direct all-reduce。

2. **TopK 的 per-rank padding mask 错杀真实 token。**
   `num_token_non_padded` 是按 attn-TP rank 切分后的局部宽度，而 Ergo
   是在每个 rank 上先对完整 DP-local batch 做 router，再切 token 做 A2A。
   直接沿用该 mask 会让 rank1 及之后的真实 token 全部变成 `-1`，只有
   row0 正确；多请求 decode 时表现为“第一个请求正常，其余请求输出
   换行/分叉”，LP 路径也会在 `solve_ipm` 处挂死。现在 Ergo 的所有
   `topk_router` 调用都显式传 `_topk_all_rows(hidden_states)`，禁用按
   rank 切片的掩码；真正的 scheduler padding 由 DeepEP dispatch 前的
   `real_tokens` 逻辑置零并补 dummy route。

修复后，四机 TP32 / EP32 / Attn-DP4、288 槽 EPLB、LP prefill dispatch
已通过以下验收（radix 开启，eager，无调试环境变量）：

- 连续两个相同单请求输出一致，均为 ` Paris.\\nThe`；
- 同 DP 4 并发、8 并发相同 prompt 输出完全一致；
- `dp32_pin_dp.py spread` 四个 DP 组输出一致；
- `dp32_smoke.py` 的 single-a/single-b 一致性及 4 路混合 prompt 通过；
- LP 路径不再挂死，`--ep-dispatch-algorithm lp` 可用于 prefill；
  decode 仍按设计走 static LP bypass，避免逐 token 求解。

当前最终启动配置使用 `--ep-dispatch-algorithm lp`、
`SGLANG_ERGO_DECODE_SHARED_SP=1`、纯 SP shared expert、
`SGLANG_ERGO_W4A8_PACKED_COMPACT=0`（非 compact 对照）以及
`SGLANG_ERGO_DEEPEP_PREFILL_MAX_TOKENS=1`。DSpark、800K 与冷/热性能矩阵
已补；GPUStack 32 卡纳管见下节。

### 四机 DSpark 与 logits 对拍（2026-12-15）

DSpark 配置：TP32 / EP32 / Attn-DP4、288 槽 EPLB、LP prefill、
target FP8 KV、draft BF16 KV、`--context-length 800000`、
`--mem-fraction-static 0.90`、shared expert 纯 SP、target verify
走 decode low-latency。短请求与 64-token 生成结果：

| 用例 | prompt / completion | 墙钟 | 接受率 / 接受长度 |
| --- | --- | --- | --- |
| short | 5 / 64 | 36.90 s | 21.7% / 2.78 |
| real-2065 | 2065 / 64 | 161.34 s | 85.9% / 8.0 |
| random-1024 | 1024 / 64 | 76.82 s | 14.2% / 2.13 |
| count | 38 / 64 | 27.35 s | 93.8% / 8.0 |
| repeat | 81 / 64 | 6.71 s | 89.1% / 8.0 |
| code | 38 / 64 | 11.22 s | 19.0% / 2.56 |

同一批 input IDs 的非投机 / DSpark logits 对拍（greedy、top-5）如下。
只比较实际生成 token 的公共前缀；random-1024 的首 token 就分叉，
这是投机轨迹差异，不是 target verify 的数值错误。

| 用例 | 公共前缀 | 平均/最大 abs Δ | top-5 重合 | top-1 一致 |
| --- | --- | --- | --- | --- |
| short | 10 | 0.0333 / 0.0801 | 92.0% | 100% |
| real-2065 | **64，完全一致** | 0.0118 / 0.1806 | 84.4% | 100% |
| count | **64，完全一致** | 0.0022 / 0.0178 | 93.8% | 100% |
| repeat | **64，完全一致** | 0.0017 / 0.0470 | 85.3% | 100% |
| code | 16 | 0.0238 / 0.2094 | 95.0% | 100% |

**720K 冷请求**（重复真实文本，cache flush 后执行，64-token decode）：
墙钟 **1787.99 s**，接受率 93.75%、接受长度 **8.0**，64 token 全部
生成完成。该结果证明 32 卡 DP4 的 800K 上下文、FP8 target KV 和
DSpark verify 链路可用；长 prefill 仍约 29.8 分钟，性能优化需单独
归因。

复现文件在远端 `/tmp/opencode/dspark32_capture.json`、
`baseline32_capture.json`、`dspark32_compare.json`、
`dspark32_long720k.json`。

### DSpark 长 prompt suffix prefill NaN 修复（2026-12-15）

DP4 + DSpark + target FP8 KV 下，2065-token prompt 被切成 2048+17 两段。
只要先执行过一次 target verify，下一次 suffix prefill 的第 4 层（Ergo 第一个
SWA 层）就会把 17 个真实 token 的 attention 输出写成 NaN，首 token 变成 0，
接受长度从 8.0 塌到约 1.14。相同请求在非投机 FP8 KV、DSpark BF16 KV 下均正常，
因此不是 DP attention 本身，也不是 DSpark accept/verify 的索引错误。

根因是两个条件叠加：

1. **DP/MLP-sync 的 padding 行产生未初始化 attention 输出。** verify 的 9 个
   真实 token 会被 pad 到 16 行。MUSA FA3 的 varlen kvcache 调用只写
   `cu_seqlens_q` 覆盖的真实行，`torch.empty` 的 padding 输出没有初始化；
   这些垃圾值在后续层变成 Inf/NaN。
2. **padding K/V 写进 physical page 0，又被 FP8 LSU 尾 tile 读回。**
   `out_cache_loc` 的 padding 槽为 0，原实现把 padding K/V 也写进 page 0。
   FP8、`page_size=64` 时 MATE 走 LSU paged-KV，`tile_n=128`；2065-token
   suffix 的最后一个 tile 覆盖 2048..2175，page-table 只有 33 项，越界
   robust load 返回 0，V load 仍读取 physical page 0。mask 不能消除
   `0 × NaN`。BF16 走 TME、tile 为 64，非投机 FP8 又不会执行 target verify
   的 padding 写入，所以两种对照都不触发。

修复在 `hardware_backend/musa/attention/flashattention_backend.py`：

- 用 `_original_num_tokens` 识别真实行，K/V 写入和 attention 调用都只保留
  真实 token，避免 dummy K/V 写 page 0；
- attention 输出按原 padded 形状补零，避免未初始化 padding 进入后续层；
- cross-attention 的 encoder KV 写入仍使用 encoder 自身长度。

已验证的负实验：`cu_seqlens_k_new=None`（metadata 与 runtime 同时置空）无效；
强制 `num_splits=1` 仍失败且输出更差；全全局 attention 改变了模型语义，不能作
正确性对照；清 KV page tail 没有覆盖 page 0。

修复后（commit `00294e122a`）2065-token prompt 顺序请求 6 次全部输出
`[251346, 251334]`。并发矩阵（每格 64-token decode，round 0 为 flush 后冷轮，
round 1/2 为热轮，吞吐单位为聚合 token/s）如下；每个 batch 内请求输出一致，
接受长度稳定，未再出现 token 0 或 `[0,108]`：

| prompt | 并发 | round 0 | round 1 | round 2 | 每请求接受长度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| real48，2065 tokens | 2 | 3.37 | 4.09 | 22.38 | 8.0 |
| real48，2065 tokens | 4 | 44.56 | 44.80 | 44.75 | 8.0 |
| count，38 tokens | 2 | 25.00 | 18.97 | 29.96 | 9.14 |
| count，38 tokens | 4 | 47.12 | 47.29 | 46.55 | 9.14 |
| repeat，81 tokens | 2 | 26.78 | 26.60 | 27.73 | 8.0 |
| repeat，81 tokens | 4 | 43.04 | 44.31 | 44.67 | 8.0 |

其中 real48 并发 2 的 round 1 含首次热身/JIT 抖动，round 2 为稳态热轮；
冷/热必须分列，不能把冷启动或单轮抖动当成稳态性能。

同 DP 4 并发（`routed_dp_rank=0`）两轮 64-token 输出完全一致，接受长度均为
8.0；1/2/4 并发容量切换两轮共 12 批全部完成。

与同样使用 FP8 KV、`SGLANG_ERGO_DEEPEP_PREFILL_MAX_TOKENS=128` 的非投机
对照相比，short、real-2065、count、repeat、code 五组 64 token 完全一致，
公共前缀 top-1 一致率均为 100%；random-1024 的公共前缀为 4，top-1 一致率
也是 100%。这说明修复没有改变真实 token 的 target logits。

**800K 验收**：799,936-token prompt + 64-token decode（合计 800,000），墙钟
**1817.32 s**，接受率 **100%**、接受长度 **9.14**，7 次 verify 后 64 个 token
全部生成完成。结果见 `dspark32_long800k_fixed.json`。长 prefill 约 30.3 分钟，
该数据只用于链路与容量验收，不能当稳态吞吐。

### GPUStack 四机 32 卡纳管（2026-12-15）

GPUStack 托管形态为模型 `ergo-musa`（ID 143）、32 个 GPU、TP32 / EP32 /
Attn-DP4、288 槽 EPLB、replicas 1；引擎与 SMG 由 GPUStack 管理，主实例可落在
136/137/138/139 中任意节点，四机上的 engine/subordinate 由 GPUStack 编排。
最终 runner 条目使用 `service_version=0.5.23`、
`backend_version=4.3`（`original_backend_version=4.3.2`）、
`dependencies={"sglang-router":"0.3.2"}`，条目见
`tools/ergo/gpustack-musa-runner-entry.json`，镜像为
`172.31.0.140:8080/library/sglang-musa:ergo-00294e122a-smg6-musa52-py312-torch2.13`
（digest `sha256:8afe726edd00289dc807c5e144400d4b0c55599244d31b879e86e293f756fe04`）。
该镜像在基底上包含 `eae0f850bf`、`6be34f6961`、`a0b68c6ace` 三个修复提交。

纳管需要同时修掉三个控制面/数据面问题：

1. **SMG 的 DP worker 发现。** PyPI `sglang-router==0.3.2` 只按 `dp_size`
   注册 worker；本服务的 `/server_info` 是 `dp_size=1, attn_dp_size=4`，
   因而只注册 1 个 worker，GPUStack 期望 4 个。改用本地
   `sgl-model-gateway` 源码构建版本仍为 0.3.2 的 wheel，使用
   `dp_size * attn_dp_size` 注册 4 个 worker，并保留 GPUStack 所需版本元数据。
2. **SMG 的 DP rank 字段。** 旧 router 写入请求体的字段是
   `data_parallel_rank`，Python SGLang 实际读取 `routed_dp_rank`。字段不匹配时
   请求会落回 DP controller 默认路由，SMG 的 `@rank` 选择没有生效。补丁在
   `tools/ergo/sglang-router-0.3.2-routed-dp-rank.patch`；wheel 为
   `sglang_router-0.3.2-cp38-abi3-manylinux_2_34_x86_64.whl`，SHA-256
   `47633de83ae8b815d3976a08db4a8ba9f0cfc4e4b3b5e9831092ecaddad3f4bd`。
3. **控制面健康探测与按 rank JIT。** GPUStack 引擎健康检查会连续请求
   `/health` 和 `/server_info`，运行时指标还会以 2 秒超时读取
   `/get_server_info`。`/server_info` 原本等待 scheduler 内部状态 RPC；长
   prefill 或 DSpark verify 时该 RPC 可能不返回，导致实例被误判失败。
   `SGLANG_SERVER_INFO_INTERNAL_STATE_TIMEOUT=0.5` 后，超时改用上一份成功
   快照，配置字段仍可读。另一个问题是首次真实请求落在某个 DP rank 时，
   该 rank 的 MATE/MUSA kernel 会现场 JIT，其他 rank 已在 DeepEP collective
   中等待；冷启动散布请求曾触发 300 秒 watchdog 的 kernel launch timeout。
   因此增加：
   - `SGLANG_WARMUP_ALL_DP_RANKS=1`：启动时向 4 个 attention-DP rank
     并发发送 routed warmup；
   - `SGLANG_WARMUP_DP_PROMPT_TOKENS=2065`：覆盖 2048 chunk 与 17-token
     suffix prefill 的 JIT 形态；
   - `SGLANG_WARMUP_TIMEOUT=1800`、`--watchdog-timeout 900`：给首次编译留
     出明确边界，避免把正常编译误判成死锁。

验证结果：

- 模型 `running`、`ready_replicas=1`；SMG `readiness` 为
  `healthy_workers=4,total_workers=4`，worker URL 为 `@0..@3`。
- GPUStack `/v1/chat/completions` 返回 200，模型名 `ergo-musa`。
- SMG `/generate` 顺序 3 次同 prompt、64-token decode 输出完全一致，接受长度
  均为 8.0；预热后的首请求 8.97 s，后两次 4.54/4.59 s。
- 直连引擎按 `routed_dp_rank=0..3` 各发一次同 prompt，4 个 rank 输出完全一致，
  接受长度均为 8.0，墙钟 4.53–8.94 s。SMG 4 并发散布到 4 个 DP rank 的请求
  全部完成；该散布用例故意改了首 token，输出和接受长度不同是预期现象，
  不用于数值一致性判定。
- 负实验：只做短 prompt 的 per-DP warmup 仍不能覆盖真实 prefill JIT；
  2065-token per-DP warmup 前，首个真实请求在单个 rank 上耗时约 139 s，
  4 并发散布约 256–520 s，并曾触发 MUSA kernel watchdog。预热后不需要
  手工逐 rank 预热，普通请求可直接由 GPUStack 入口进入。

长上下文与冷/热性能沿用本文件前述手工 32 卡基线；GPUStack 入口下的
799,936-token 验收见下节。

### Prefill 瓶颈拆解与生产暂停（2026-12-16）

用户明确要求：未调好前不使用生产 GPUStack 部署，先调优。模型 `ergo-musa`
（ID 143）已缩到 **replicas 0**，模型配置、runner 条目和镜像保留；当前只使用
手工开发容器，不通过生产 GPUStack 入口。800K 长测已中止，后续先按 2K/8K/80K
口径分析，不继续加码长上下文。

使用 MUPTI + `SGLANG_ERGO_BLOCK_PROFILE=1` 对单个 2048-token prefill chunk
做 kernel 级拆解（DP4，热内核、冷缓存，`max_new_tokens=1`）。GPU 侧总时间
4.267 s，主要成分如下：

| 区域 | 时间 | 占 prefill | 说明 |
| --- | ---: | ---: | --- |
| `ergo_deepep_dispatch_combine` | 3.732 s | 87.5% | 包含 dispatch、本地专家、combine |
| ├ DeepEP combine kernel（含 barrier 等待） | 1.643 s | 38.5% | 126 次，约 13 ms/次 |
| ├ W4A8 grouped GEMM | 1.107 s | 26.0% | 252 次 |
| ├ MXFP8 quant | 0.408 s | 9.6% | 126 次 |
| ├ ReLU² + MXFP8 | 0.204 s | 4.8% | 126 次 |
| └ DeepEP dispatch kernel | 0.117 s | 2.7% | 126 次 |
| `ergo_router`（GPU） | 0.327 s | 7.7% | 其中 IPM 0.158 s |
| `ergo_attention`（GPU） | 0.104 s | 2.4% | 不是瓶颈 |

32 个 EP rank 的 combine 都在 1.49–1.80 s，W4A8 在 0.78–1.18 s 间波动。
进一步按层对齐同一 DP 组内 8 个 rank 的 W4A8 与 combine：二者相关系数
为 **-0.9985**；单独看 W4A8 的跨 rank 变异系数约 46%，单独看 combine
约 34%，但 `W4A8 + combine` 的变异系数只有约 1%。这说明 combine kernel
的墙钟大部分是在等慢 rank 完成 W4A8（barrier），不是纯通信时间；
**根因是 W4A8 计算量及其 padded-tile 级负载不均**，combine 是等待的
受害者。attention、CPU 调度和 LP 不是主因。

已做 A/B：

| 配置 | 2K TTFT | 8K TTFT | 结论 |
| --- | ---: | ---: | --- |
| DP4 基线（cap 128、单 HCA、mem 0.90） | 4.18–4.23 s | 17.16–17.19 s | 对照 |
| DP2 / TP16 / EP16 单请求 | 4.92 s | 19.12–19.31 s | 更慢；不采用 |
| DP2 双 DP 并发 | 8.11 s/2 请求 | 34.65 s/2 请求 | 聚合吞吐与 DP4 同量级，不改善单请求 |
| DP4 cap 256、mem 0.85 | 4.03–4.08 s | 16.43–16.48 s | 有效，KV 823,744 tokens |
| DP4 per-rank HCA | 3.99–4.05 s | 16.19–16.26 s | 有效 |
| **DP4 cap 256 + per-rank HCA、mem 0.85** | **3.83–3.89 s** | **15.61–15.69 s** | 当前最佳，约 8–9% 提升 |
| DP4 compact、mem 0.80 | 3.90 s | 15.83 s | 仅小幅收益，KV 降到 602,496，不采用 |
| DP4 uniform tasks | 约 100 s | — | 负优化，已回退 |
| `_topk_all_rows` 标量缓存 | 无变化 | 无变化 | 该处只是 GPU 同步点，不是根因 |

cap 256 需要同时把 DeepEP low-latency buffer 按 cap 预分配，否则
`clean_low_latency_buffer` 会越界；cap 512/8192 在 80 GB 卡上会 OOM 或
无法容纳 800K KV。当前最佳配置的 KV 容量为 823,744 tokens，仍覆盖
800K，但余量很小。per-rank HCA 使用本地 rank 到
`mlx5_3/2/1/0/5/4/9/8:1` 的映射，避免所有 rank 挤在单个 400G 端口。

另一个首请求问题是形状相关 JIT：只 warmup 2065 后，首次 2048 约 120 s、
首次 8192 约 115–122 s，热后分别约 4 s/16 s。已把 per-DP warmup 扩展为
`SGLANG_WARMUP_DP_PROMPT_TOKENS_LIST="2048,2065,8192"`，启动时逐长度、
逐 DP rank 预热；80K 是否需要额外长度待后续按 80K 口径验证。

当前调优代码提交为 `c6b7ca039e`，对应镜像
`172.31.0.140:8080/library/sglang-musa:ergo-c6b7ca039e-musa52-py312-torch2.13`
（digest `sha256:0cdc96d87cbfc468a482b7022e2e8580a8dd924d5f745bfe77ce4fa523d1c256`）。

最终手工镜像按 `2048,2065,8192` 逐长度、逐 DP rank 预热后，首个请求不再
支付百秒级 JIT：2048 为 3.89 s、2065 为 4.33 s、8192 为 15.59 s。
同 DP 4 并发 2065-token prompt、64-token decode 两轮输出完全一致，接受长度
均为 8.0；round 0 为 24.43 s（batch-4 首次编译），round 1 为 8.38 s。
GPUStack 模型配置已同步为调优参数并保持 replicas 0；在用户确认前，
不恢复生产副本。

### 按 W4A8 padded tile 重排 EPLB（2026-12-16）

确认 combine 主要是 barrier 等待后，进一步按 prefill 真实路由统计重排
288 槽 EP32 map。原 map 只按 token 数均衡，W4A8 实际代价取决于每个
expert 的 padded M16 tile 数。`rebalance_eplb.py --metric tiles` 用 32 rank、
每 rank 9 槽做贪心重排后，63 个 MoE 层的 tile max/mean 从平均 **2.73**
降到 **1.63**，最大层从 3.85 降到 2.22，63/63 层均改善。新 map 为
`tools/ergo/eplb_map288_ep32_tile.json`。

同口径复测（DP4、cap 256、per-rank HCA、mem 0.85，热内核、冷缓存）：

| prompt | 重排前 TTFT | tile 重排后 TTFT |
| --- | ---: | ---: |
| 2048 | 3.83–3.89 s | **3.34 s** |
| 2065 | 4.33 s | **4.01 s** |
| 8192 | 15.61–15.69 s | **13.67 s** |

MUPTI 复核：MoE dispatch/combine 区域从 3.731 s 降到 **2.873 s**；
combine 墙钟从 1.626 s 降到 **1.060 s**，W4A8 从 0.996 s 降到 **0.834 s**。
这说明收益确实来自 W4A8 计算和 barrier 等待一起下降，而不是单纯通信
调参。相同 2065-token、64-token decode 的四并发输出与基线逐 token 一致，
接受长度仍为 8.0；热轮 8.50 s。

**这对长上下文尤其重要。** 长 prompt 会被切成大量 2048-token prefill
chunk，每个 chunk、每一层都要等最慢的 W4A8 rank；tile 负载不均造成的
barrier 等待会随 chunk 数近似线性累积，而不是只影响首 token 一次。
因此 tile 级 EPLB 重排是长上下文 prefill 的必要优化，收益面比短请求更大。
目前只完成了 2K/2065/8K 实测，80K/800K 的具体收益仍待按 80K 口径复测，
不能直接外推长上下文倍数。

### Prefill 算力标定与上限（2026-12-16）

需要区分“硬件 FP8 峰值”和“Ergo 当前 kernel/系统的有效吞吐”，两者不能
混用。

**Dense FP8 校准**：在 S5000 上用 `torch._scaled_mm` 做
8192×8192×8192 FP8 GEMM，单卡实测约 **689 TFLOPS/卡**；8 卡同时跑时
各卡约 **614–668 TFLOPS**，均值约 **642 TFLOPS/卡**。这是短时 dense
微基准，不是厂商规格，也不代表 MoE serving 能达到该值。按单卡线性外推，
32 卡硬件峰值约 **22.0 PFLOPS**；按 8 卡并发均值外推约 **20.5 PFLOPS**，
后者更适合作为多卡利用率分母。

**Ergo 有效 FLOPs**：短上下文先只算 63 个 MoE 层、每 token 选 8 个专家，
每个专家 W13+W2 共 `4 × hidden × moe_intermediate` FLOPs，因此

```
63 × 8 × 4 × 8192 × 4096 ≈ 67.6 GFLOP/token
```

不含 attention、shared expert、padding 和通信。对应理想计算屋顶线约为
`20.5–22.0e15 / 67.6e9 ≈ 303,000–325,000 token/s`，这只是完美 scaling、
无通信、无 padding 的理论上限，**不是可实现的 serving 指标**；长上下文
还要另加 attention 的平方项。

**当前 W4A8 路径校准**：单卡 grouped W4A8 微基准约为 **6.5 TFLOPS/卡**
（约 dense FP8 峰值的 1%）。按该 kernel 算力做计算上限，32 卡约
`32 × 6.5e12 / 67.6e9 ≈ 3,100 token/s`。当前端到端约 600 token/s，
约为该 kernel 计算上限的 19%；差距来自量化/激活、tile padding、
DeepEP barrier、attention 和 kernel launch 等串行开销。

因此“上千 token/s”不是硬件峰值问题，而是当前 grouped W4A8 kernel 和
串行执行形态的问题：需要提高 W4A8 主循环效率、融合量化/ReLU²，并让
通信与计算重叠。上述 FLOPs 只按有效 token/专家计算，未把 padding 计入
实际硬件工作量；真实效率会更低。

### MATE MegaMoE 裸跑对照：硬件不是 1% 利用率的主因（2026-12-16）

为确认低利用率是否来自 S5000 本身，用摩尔 MATE 0.2.8.post1 自带的
`bench_mega_moe_prefill.py` 在 138 上裸跑 8-rank `fp8_fp8_mega_moe`，
形状取 Ergo 的 `hidden=8192、intermediate=4096、topk=8`，事件计时取各
rank 最大值、10 次样本的中位数。为避免 Kineto/MUPTI 加载影响 MCCL，
这里只保留端到端事件计时，不使用原脚本的 Kineto 分阶段结果。

两者 FLOPs 都按各自实际 GEMM 工作量计算：MATE 的 W13 是门控的
`H → 2I`，我方非门控 W13 是 `H → I`，所以不能直接比较延迟，只能比较
归一化后的 TFLOPS/MFU。下表的“每卡本地形状”按平均路由行数对齐；
MFU 分母取上述 8 卡并发 dense FP8 均值 642 TFLOPS/卡。

| 每卡本地专家形状（有效路由行数） | MATE p50 | MATE TFLOPS/卡 | MATE MFU | 我方完整本地专家 p50 | 我方 TFLOPS/卡 | 我方 MFU | 算力比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 专家 × 约 228 行（2,048 / 2,052） | **1.923 ms** | **214.37** | **33.4%** | 44.023 ms | 6.256 | 0.97% | **34.3×** |
| 9 专家 × 512 行（4,608） | **3.547 ms** | **261.53** | **40.7%** | 93.650 ms | 6.604 | 1.03% | **39.6×** |
| 32 专家 × 512 行（16,384） | **9.976 ms** | **330.65** | **51.5%** | 330.654 ms | 6.651 | 1.04% | **49.7×** |
| 32 专家 × 2048 行（65,536） | **33.483 ms** | **394.06** | **61.3%** | 1325.340 ms | 6.637 | 1.03% | **59.4×** |

我方“完整本地专家”包括 MXFP8 输入量化、W13、ReLU²+量化、W2 和
RMSNorm/归一化，不含 DeepEP dispatch/combine；MATE 端到端包含其融合
kernel 内的路由/dispatch/combine。也就是说，我方口径反而少算了一部分
开销。另测我方 9 专家 × 228 行的纯 W13+W2 kernel 合计约 42.925 ms、
**6.416 TFLOPS/卡**，与完整路径接近，说明本地量化/激活不是主要差距。

这个对照**不支持“硬件本身只能跑到约 1%”的判断**：同一硬件上，摩尔
自己的 FP8 MegaMoE 能跑到约 214–394 TFLOPS/卡、33%–61% MFU。双方数值
契约不同，不能把 394 TFLOPS 直接当作 MXFP4 的可达承诺：

- MATE：FP8×FP8、per-K128 scale、M256×N256×K128、TME 双缓冲、
  4 个 MMA squad、门控 SwiGLU；
- 我方：MXFP4 权重在线解码、MXFP8 per-K32 scale、M16×N64×K32、
  128 线程串行 K32 scale/MMA、非门控 ReLU²。

因此，后续若继续冲 1000 token/s，第一优先级应是重做 W4A8 主循环和
tile/流水形态，而不是继续归因于硬件或只调 DeepEP。FP4 解码和 per-K32
scale 确实有额外成本，但目前没有证据表明它们足以解释 34–59× 的差距；
需要同形状消融才能拆分。即使 W4A8 大幅提速，combine/barrier 与负载均衡
仍需单独处理，端到端收益不能按 kernel 倍数直接外推。MATE 当前也只支持
节点内至多 8 rank，上述数字不是 32 卡 serving 预测。

### MUBIN FP4FP8 W4A8 裸算子参考（2026-12-16，非候选）

继续补测了 MATE mubin 里更接近我方权重格式的 W4A8：
`masked_moe_gemm_mixed_dtype(..., mixed_dtype="fp4fp8", backend="mubin",
a_quant_recipe=(1,-1), b_quant_recipe=(1,32))`。它直接消费 packed E2M1
权重和 UE8M0 per-K32 weight scale，但激活只有 **per-token scale**，不是
我方 per-K32 activation scale；输出为 BF16。W13、W2 分开调用，不含
ReLU²/量化/归一化。

**该算子只能作为性能上限参考，不能作为接入候选：真实模型运行会出现
NaN。** 下面的构造/随机数据 `finite=true` 只说明 benchmark 调用和计时
链路正常，不构成数值验收；此前 K3.1 真实 checkpoint 的 MUBIN 探针也
留下过 NaN/数值未闭合记录。

计时用 MUSA event，另用 host wall 复核；两者相差约 ±4%，排除了 persistent
kernel 被 event 明显测短的问题。下表 MUBIN 为纯 W13+W2 GEMM；我方 W13
包含已融合的 ReLU²+MXFP8 epilogue，W2 为 GEMM，因此不是严格同边界，
但作为“硬件/主循环能到哪里”的参考仍有意义。

| 每卡本地形状（有效路由行数） | MUBIN W13+W2 | MUBIN TFLOPS/卡 | MUBIN MFU | 我方 W13(fused)+W2 | 我方 TFLOPS/卡 | 时间比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 专家 × 约 228 行（2,052） | **0.599 ms** | **459.73** | **71.6%** | 42.925 ms | 6.416 | **71.7×** |
| 9 专家 × 512 行（4,608） | **1.123 ms** | **550.81** | **85.7%** | 91.328 ms | 6.772 | **81.3×** |
| 32 专家 × 512 行（16,384） | **3.806 ms** | **577.80** | **89.9%** | 322.485 ms | 6.819 | **84.7×** |
| 32 专家 × 2048 行（65,536） | **15.485 ms** | **568.05** | **88.4%** | 1290.868 ms | 6.814 | **83.4×** |

这进一步说明：**FP4 权重本身并不是我方只能跑到约 1% MFU 的充分理由**；
同为 packed FP4 的参考实现，在构造数据上能跑到数百 TFLOPS。但不能据此
承诺我方 per-K32 activation scale 版本也能直接达到该数值，更不能绕过
真实模型 NaN 去使用 MUBIN。它的价值是提供主循环/大 tile/流水的性能
上限参照；我方仍需独立实现并完成真实权重数值验收。

### W4A8 TME prefill 与 K-major scale 布局（2026-12-16）

继续优化时把两条问题分开处理：MUBIN 的 NaN 只能作性能参考；我方
prefill 低利用率则来自可改的实现形态。此前 W4A8 的 weight scale 是
`[E,N,K/32]` N-major，内层每个 K32 要按 `blocks` 跨步读 64 个 FP32
scale，实际产生大量无谓访存事务；同时 W13/W2 没有使用 TME，权重和
scale 都靠普通 global load 供给。

本轮改动：

- W4A8 的 scale 在加载时一次性从 `[E,N,K/32]` 无损转置为
  `[E,K/32,N]`，所有 W4A8 kernel 统一按 K-major 读取；reference backend
  仍保留原布局。
- 新增 `w4a8_grouped_m16_dual_n64_tme.cuh`：M16 双 N64 task、
  packed-W TME、W-scale TME、A/scale LDGSTS、下一 K32 预取，输出仍为
  FP32；W13 后接原有 ReLU²+MXFP8 量化，W2 后接原有归一化。
- **TME 成为 prefill 的正式路径**（`tokens > 128` 且 N/K 对齐），不再
  通过 `SGLANG_ERGO_W4A8_PREFILL_TME=0` 回退到旧 prefill GEMM。旧
  pair-M/M16 路径只保留给 decode 和不支持的形状。
- 修复 pair-M 冷 expert 的负行数回绕：`counts_pairs` 会把 1–31 行的
  expert 补成 32 行并生成第二个 M16 task，`valid_rows0` 可能为负；
  原代码在无符号循环边界下会变成巨大正数，造成非法访存。现在先钳到
  0。该修复也覆盖 compact pair-M 路径。

**裸 W13+W2 微基准**（真实形状、K-major scale；我方 W13 含
ReLU²+MXFP8 epilogue）：

| 每卡本地形状 | 旧 M16/pair 路径 | TME 路径 | 加速比 |
| --- | ---: | ---: | ---: |
| 9 专家 × 约 228 行 | 42.673 ms / 6.45 TFLOPS | **12.937 ms / 21.29 TFLOPS** | **3.30×** |
| 9 专家 × 512 行 | 91.328 ms / 6.77 TFLOPS | **26.536 ms / 23.31 TFLOPS** | **3.44×** |
| 32 专家 × 512 行 | 322.485 ms / 6.82 TFLOPS | **90.797 ms / 24.22 TFLOPS** | **3.55×** |
| 32 专家 × 2048 行 | 1290.868 ms / 6.81 TFLOPS | **351.092 ms / 25.05 TFLOPS** | **3.68×** |

**真实权重 prefill 路径**（layer 1、9 个本地 expert、真实 MXFP4 权重，
TME 与旧 pair-M 输出逐位一致）：

| tokens | 旧 pair-M | TME | 加速比 |
| --- | ---: | ---: | ---: |
| 256 | 31.006 ms | **13.586 ms** | **2.28×** |
| 512 | 61.315 ms | **26.291 ms** | **2.33×** |
| 2048 | 245.261 ms | **105.551 ms** | **2.32×** |

四机 DP4 冷请求复测（同一启动脚本、tile EPLB map、2K/2065/8K，
`cached_tokens=0`）：

| prompt | 此前最佳 TTFT | TME TTFT |
| --- | ---: | ---: |
| 2048 | 3.34 s | **1.96 s** |
| 2065 | 4.01 s | **2.58 s** |
| 8192 | 13.67 s | **7.63 s** |

TME 路径在真实权重、真实四机路由和 DSpark warmup 下均通过；上述
TTFT 是端到端结果，不是 kernel 线性外推。当前仍与 MUBIN 参考上限
有差距，但 MUBIN 的真实模型 NaN 没有改变，不能作为替换候选。

在 TME 基础上又实现了 **W13 融合 ReLU²+MXFP8 epilogue**，避免 W13
FP32 输出写回 HBM 再读出量化（提交 `24fc514cfd`）。该 kernel 保持
K-major packed weight/scale 供给，在 SMEM 中完成 ReLU²、BF16 舍入和
per-K32 MXFP8 量化；单卡真实权重对拍逐位一致，v2 单 pipeline 版本的
W13+量化微基准约快 **8%–19%**。它目前是显式 opt-in：
`SGLANG_ERGO_W4A8_FUSED_W13_PREFILL=1`，默认仍走已验证的 generic TME。

长 prefill/warmup 后 DSpark 8 并发曾在 `fused_kv_norm_rope_write` 触发
illegal memory access/超时；全旧 generic TME 路径同样复现，关闭 fused
KV bundle cache 也无效，因此不是 W13 融合引入的回归。该问题尚未定位，
在修复前不把 W13 融合路径用于生产。

### BF16 自量化 FP8 与 DeepEP+MATE 组合（2026-12-16）

官方 `Amazon-FMR/Ergo-mxfp8` 的权重是 FP8 E4M3 `[E,N,K]`，scale 为
U8 `[E,N,K/32]`，属于 per-K32 量化；MATE 当前高速 8-bit MoE GEMM 要求
`(m,n,k)=(1,128,128)` 的 scale 粒度，不能直接消费。把 K32 scale 合并成
K128 也不是无损转换，激活的量化语义也不能沿用。因此停止 MXFP8 下载，
改由 `Amazon-FMR/Ergo-bf16` 自行量化；BF16 下载在 CPU 算力机
`yidiya-cpu-135` 上进行，目标为共享目录 `/mnt/share/models/Ergo-bf16`，
不占用 GPU 机器下载带宽。

自量化的目标契约是：**权重 FP8 `[E,N,K]` + FP32 scale `[E,N/128,K/128]`
（128×128 block scale），激活动态 per-row K128 FP8**。BF16 原始专家
张量布局是 `[E,K,N]`（`up_proj [256,8192,4096]`、`down_proj
[256,4096,8192]`），转换时必须先转置成 `[E,N,K]`，不能直接按原形状量化。
先对 layer 1 的 9 个专家做真实权重转换、精度对拍和 MATE 调用，再决定
全量转换与加载接入；官方 MXFP4/TME 仍是当前唯一已验证的生产路径。

layer 1 样本已用 Xet 按字节范围取出（9 个专家、BF16 原始布局），完成
转换和 MATE 调用。权重本身相对 BF16 的 Frobenius L2 误差约 **2.65%**；
与官方 MXFP8 K32 样本互相比对也在同一量级，说明转置和 K128 量化链路
没有走错布局。用随机正态激活、每 expert 128 行做链路验证：

| 指标 | W13 `up_proj` | W2 `down_proj` |
| --- | ---: | ---: |
| FP8 权重相对 BF16 的 L2 误差 | 2.650% | 2.641% |
| FP8 路径输出相对 BF16 路径 | 3.695% | 2.780% |
| MATE 输出相对手工反量化 matmul | 0.303% | 0.180% |

MATE `masked_moe_gemm_8bit` 单次 W13/W2 分别约 **0.239/0.238 ms**；
包含两次动态量化、W13、ReLU²、W2 的本地链路中位数约 **0.903 ms**
（9 专家 × 128 行，未含量化以外的路由、RMSNorm 和 DeepEP）。这些数字
只说明真实权重下链路可运行、GEMM 与手工反量化基本一致；**随机激活的
输出相对误差不是端到端精度验收**，全量转换前仍需真实激活分布和模型
输出评估。

产物在共享目录 `/mnt/share/models/ergo-fp8-sample/`：
`layer1-experts0-8-bf16.safetensors`（原始布局样本）、
`layer1-experts0-8-fp8-k128.safetensors`（FP8 权重与 block scale）及
对应 JSON 报告。

### 为什么我方 W4A8 只有约 25 TFLOPS：同形状主循环对照（2026-12-16）

用完全相同的非门控形状补了一组纯 GEMM 对照：9 个专家、每 expert
512 行、W13 为 `8192 → 4096`、W2 为 `4096 → 8192`，总有效计算量为
**0.618475 TFLOP**。以下都是 W13+W2，不含 DeepEP、attention、RMSNorm；
我方 W13 也不含额外激活量化 epilogue。

| 实现 | 权重/激活与 scale | W13+W2 | 有效算力 |
| --- | --- | ---: | ---: |
| 我方 TME | FP4 权重、FP8 激活；权重/激活均 per-K32 scale | 24.076 ms | **25.69 TFLOPS** |
| MATE `masked_moe_gemm_8bit` | FP8×FP8；128×128 block scale | 1.330 ms | **464.9 TFLOPS** |
| MATE `ragged_m_moe_gemm_8bit` | FP8×FP8；128×128 block scale | **1.078 ms** | **573.9 TFLOPS** |
| MUBIN FP4FP8（仅参考） | FP4 权重 per-K32、激活 per-token scale | **1.118 ms** | **552.8 TFLOPS** |

**同样是 FP4 权重，MUBIN 参考实现能到约 553 TFLOPS**，所以“FP4
本身只能跑二三十 TFLOPS”不成立。MUBIN 真实模型会 NaN、激活 scale 也
是 per-token，不能作为接入候选；但它足以证明主循环形态才是主因。

从生成 kernel 和我方源码可以直接看到结构性差异：

| 结构项 | 我方 TME | MATE `ragged_m` |
| --- | --- | --- |
| CTA tile | M16 × N128（双 N64）× K32 | **M256 × N256 × K128** |
| 线程 / MMA squad | 128 / 1 | **512 / 4（2×2）** |
| 供给路径 | W 走 TME，A/scale 走 LDGSTS；单级 raw pipeline | **A/B 都走 TME；stage2 双缓冲** |
| scale | 每 K32 都参与 FP32 累加修正 | **每 128×128 block 一个 scale** |
| W13 每 expert CTA 数 | 32×32×256 = **262,144** | 2×16×64 = **2,048** |
| 每 CTA 计算量 | 0.131 MFLOP | **16.777 MFLOP** |
| 每 CTA 逻辑搬运量 | 3,136 B | **约 66.6 KB** |
| 算术强度 | **约 41.8 FLOP/B** | **约 252 FLOP/B** |

这里最关键的是 **M 维复用**。M=512 时，我方 M16 要切成 32 个 M-tile，
同一份权重会被反复加载 32 次；MATE M256 只需 2 个 M-tile，权重读取次数
直接少 16 倍。N256 又比我方 N128 少一倍 A tile 重复读取；K128 让 scale
应用次数比我方 K32 少 4 倍，TME 事务也更大。CTA 数则相差 128 倍，小
CTA 的调度、barrier 和供数开销不能被大 tile 摊薄。

按 8 卡并发 dense FP8 校准值 642 TFLOPS/卡归一化，我方纯 GEMM 约
**4.0%**，MATE/MUBIN 约 **86%–89%**。实测差距大于 6 倍算术强度差，
说明我方的小事务和单 squad 流水还进一步损失了带宽与 MMA 利用率；要
精确拆分 DRAM/L2 命中仍需硬件计数器，但主循环结构的主因已经明确。

这也解释了为什么之前的 TME/K-major 优化“很努力但只有二十多 TFLOPS”：
它把旧 M16/pair 路径从约 6.45 提到约 25 TFLOPS，已经是约 4 倍，但只
改善了供给方式，**没有改变 M16 的权重复用、K32 scale 和单 squad 结构**。
继续微调这条主循环很难追到数百 TFLOPS；prefill 应转向大 tile、多 squad、
双缓冲 TME，或者直接使用 MATE FP8。decode 的小 M 形状不能照搬大 tile，
仍需单独保留小 M/K-split 路径。

**MATE 组合的边界**：

- `MegaMoESymmBuffer` 断言通信组大小不超过 8，并依赖 MUSA IPC，因此
  MegaMoE 只能做同机 EP≤8；跨机组合改用 DeepEP + MATE 本地 MoE GEMM。
- MegaMoE 的 L1 固定为 `[E,2I,H]`，激活仅支持 SwiGLU/SiTU，不能直接表达
  Ergo 非门控 ReLU² 的 `H → I` W13。此前同机 EP8 数据只能作为通用
  SwiGLU 形状的性能参考，不是可替换实现。
- DeepEP low-latency dispatch 的 `use_fp8=True` 输出为 per-K128 FP8 和
  FP32 scale，正好能接到 MATE 的 `(1,128,128)` 路径；跨机 EP16/EP32 均已
  跑通。

四机 EP32、288 槽（每 rank 9 个本地专家）实测如下。形状为
`H=8192、I=4096、topk=8`、非门控 ReLU²；计时取 32 rank 的最大 MUSA
Event 时间，3 次样本的中位数。计时范围包含 low-latency dispatch、W13、
ReLU²+K128 量化、W2 和 low-latency combine，不含 attention、shared
expert、router 和 RMSNorm；使用均匀随机路由，只验证组合可运行和性能，
**不是真实模型精度或端到端加速结论**。

| 每 rank token 数 | `ragged_m_moe_gemm_8bit` p50 | `masked_moe_gemm_8bit` p50 |
| ---: | ---: | ---: |
| 1 | **1.552 ms** | 6.976 ms |
| 8 | **2.464 ms** | 7.070 ms |
| 128 | **14.771 ms** | 15.149 ms |
| 256 | **27.786 ms** | 28.717 ms |
| 2048 | **221.425 ms** | 222.828 ms |

小 token decode 下 `ragged_m` 明显更快；到 2048 token/rank 时两者基本
打平。2048 用例首次运行曾在测试脚本的整槽位 FP32 激活临时张量上 OOM，
改为按 expert 分块量化后通过，不是 MATE GEMM 本身的容量结论。

同机 EP8 `fp8_fp8_mega_moe` 的通用 SwiGLU 形状也完成了冒烟和计时：
128/256/2048/8192 token 分别约 **3.795/3.696/9.907/33.684 ms**，输出
有限；但它既不能跨机，也不能直接表达 Ergo 的非门控 W13，因此只保留为
性能上限参考。跨机可落地组合目前是 **DeepEP + MATE 本地 FP8 MoE GEMM**，
下一步必须补齐真实 BF16→FP8 权重、真实激活分布下的数值对拍，再评估
端到端收益。
