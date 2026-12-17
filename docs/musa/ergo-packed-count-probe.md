# Ergo packed_count 探针

## 目的

`ErgoRoutedExperts.forward_packed` 收到的 `counts` 是 DeepEP 返回的
**物理本地 expert 槽位**计数。它和 router 的逻辑 expert 统计不是一回事：
后者发生在 dispatch 前，无法显示空 rank 为保活 combine 而注入的零权重
路由。

当前代码中，`deepep_low_latency_forward` 会把 padding 行的 route 置为
`-1`，并给每个需要保活的空/部分空 rank 留一条 expert 0 的零权重路由：

```python
local_ids[local_real:] = -1
local_weights[local_real:] = 0
local_ids[local_real, 0] = 0
```

`capacity=1` 且 31 个 rank 空闲时，理论上最多有 31 条这类路由集中到
物理 expert 0。它们是否进入 `packed_count`、是否让本地 GEMM 多执行
M16 tile，需要实测，不能仅凭源码下结论。

## 默认关闭的采集开关

设置以下环境变量后，Ergo 会在每次 `forward_packed` 前保存物理
`packed_count`：

```bash
SGLANG_ERGO_PACKED_COUNT_RECORD_DIR=/path/to/packed_counts
SGLANG_ERGO_PACKED_COUNT_RECORD_INTERVAL=1
```

输出文件：

```text
packed_count_layer{layer}.rank{global_rank}.step{step}.pt
```

每个文件是一个 dict：

- `layer`：模型层号；
- `rank`：全局 rank；
- `step`：该层探针调用序号（prefill 一个 step 可能有多个 chunk）；
- `max_routes`：本次 `forward_packed` 的路由容量；
- `packed_count`：CPU int tensor，物理本地 expert 槽位计数。

未设置 `SGLANG_ERGO_PACKED_COUNT_RECORD_DIR` 时，调用点直接使用原始
`self.experts.forward_packed`，不增加 Python 包装开销。

## 与逻辑路由统计联合使用

如需对比真实路由与 dummy 路由，可同时设置已有的：

```bash
SGLANG_ERGO_LOAD_RECORD_DIR=/path/to/logical_counts
SGLANG_ERGO_LOAD_RECORD_INTERVAL=1
```

该目录保存 dispatch 前的逻辑 expert 计数。分析时还需结合 EPLB 的
`physical_to_logical` 映射，把物理槽位还原到逻辑 expert。重点观察：

1. 物理 expert 0 的 `packed_count` 是否在空闲 rank 上异常偏高；
2. `packed_count` 与逻辑计数的差值是否等于保活 dummy 数；
3. 差值是否把某个 expert 推过 16 行边界，导致额外 M16/M32 tile。

读取示例：

```python
import torch
row = torch.load(
    "packed_counts/packed_count_layer1.rank0.step0.pt",
    map_location="cpu",
)
print(row["packed_count"], row["max_routes"])
```

## 当前证据边界

截至 2026-12-17，138/139 的 stock 容器内没有运行中的 SGLang 服务，
也未找到历史 `moe_dump_summary*.json`。因此这里只落采集能力和代码
审计结论，没有把构造分布冒充真实 trace。真实 `packed_count` 必须在
四机服务启动后采集；136/137 基础服务不在本次操作范围内。