# Ergo M32N64 decode 集成（2026-12-19）

## 结论

M32N64 direct K-split 已作为 **opt-in** 路径接入 `w4a8_packed_expert_forward`，
用于 `max_rows > 16` 的 packed decode。分派按每个专家的实际行数进行：

- `expert_rows <= 16`：M16 direct K-split；
- `expert_rows > 16`：M32N64 direct K-split；
- 两者共用同一 K-split 和 partial 缓冲，不需要主机同步，保持 graph-safe。

默认关闭，避免在真实四机路由和端到端复测前改变生产行为。

## 启用方式

```bash
export SGLANG_ERGO_W4A8_M32=1
# 推荐同时固定 M16/M32 的共同 split，保证与同 split M16 基线逐位一致
export SGLANG_ERGO_W4A8_PACKED_W13_SPLIT=4
export SGLANG_ERGO_W4A8_PACKED_W2_SPLIT=2
```

M32 路径按形状选择 split：

- `N=4096`：W13 split4；
- `N=8192`：W2 split2；
- `_m32_ksplit()` 会继续降 split，保证每个 split 有偶数个 K32 block。

不设置 `SGLANG_ERGO_W4A8_M32` 时，行为与原 M16 路径一致。

## 实现

新增：

- `python/sglang/kernels/csrc/ergo_musa/w4a8_grouped_m32_n64_ksplit_direct.cuh`
  - `k32::m32_n64_direct::launch_m32_n64_ksplit_direct`；
  - 保留 per-K32 A/W scale、FP32 partial ABI 和 M16 K-split reduce；
  - 支持 `row_min/row_max`，用于按专家实际行数分流。
- `w4a8_grouped_m32_n64_ksplit` Torch op；
- M16 direct op 增加可选 `row_min/row_max` 参数，默认值保持原行为。

修改：

- `ergo_musa_layout.py`
  - `w4a8_packed_expert_forward` 在 `use_m32` 下同时构建 M16/M32 两套 task 表；
  - W13/W2 分别调用 M16（rows≤16）和 M32（rows>16），共享 partial；
  - compact 路径保留实验性 M32 入口；其 `use_tme` 条件通常优先，不能把它当作本次 decode 收益来源。

## 正确性

在 138 上用生产 `-O2` 扩展完成：

1. **算子级对拍**
   - M16/M32 同 split、同 partial ABI；
   - rows=1/16/17/24/31/32、混合行数、空 expert；
   - N=4096/K=8192、N=8192/K=4096、K=384/640；
   - 全部 `bad=0`、`max_abs=0`。

2. **packed 非紧凑路径**
   - `SGLANG_ERGO_W4A8_PACKED_W13_SPLIT=4`、`W2_SPLIT=2`；
   - rows=1/16/17/32/33/64/128、混合行数、max_rows=16/32/64/128；
   - M32 与同 split M16 输出逐位一致（`exact=1.0`）。

3. **compact 路径**
   - 在 `use_tme=False` 的可触发形状上与 M16 逐位一致；
   - E9 常规 compact 形状通常因 `use_tme=True` 走 TME，本次收益不来自该路径。

## 性能

138、E9、hidden=8192、intermediate=4096、生产 `-O2`，packed 非紧凑
完整前向（含量化、激活、归一化），M16/M32 均使用 W13 split4、W2 split2：

| 实际行数/expert | max_rows | M16 | M32 双路分派 | 加速比 |
|---|---:|---:|---:|---:|
| 128 | 128 | 7.1404 ms | **4.7004 ms** | **1.519×** |
| 64 | 64 | 3.6492 ms | **2.5018 ms** | **1.459×** |
| 32 | 32 | 1.8968 ms | **1.4271 ms** | **1.329×** |
| 17 | 32 | 1.7518 ms | **1.2964 ms** | **1.351×** |
| 混合 0/1/3/16/17/24/31/32 | 32 | 1.2227 ms | **0.9959 ms** | **1.228×** |
| 16 | 16 | 1.0516 ms | 1.0531 ms | 0.999× |
| 1 | 32 | 0.9335 ms | 0.9729 ms | 0.960× |

`rows=1, max_rows=32` 仍会构建并启动 M32 空任务，约 4% 调度开销；
这是当前 opt-in 实现的已知边界。M16/M32 按实际行数分派避免了此前
M32 处理稀疏专家约 15% 的回退。

## 未验证边界

- 138/139 当前没有四机 SGLang 服务和真实 `packed_count` trace；
- 尚未完成 2K/8K/80K 端到端复测；
- 因此本文只确认算子/packed 前向的正确性和局部收益，不宣称 serving
  吞吐提升，也不改变默认生产路径。