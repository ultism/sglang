import torch
from sglang.kernels.ergo_musa_ops import (
    build_tasks,
    quant_mxfp8_packed_bf16,
    relu2_mxfp8_packed_noact,
    route_rmsnorm_normalize_packed_bf16,
    w4a8_grouped_m16_n64_ksplit,
)
from sglang.kernels.ergo_musa_layout import w4a8_packed_expert_forward

E, H, I = 17, 8192, 4096
device = "musa"
torch.manual_seed(123)
weights = {
    "up_proj": torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=device),
    "up_scale": (
        torch.rand(E, I, H // 32, dtype=torch.float32, device=device) * 0.01 + 0.001
    ).transpose(1, 2).contiguous(),
    "down_proj": torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device),
    "down_scale": (
        torch.rand(E, H, I // 32, dtype=torch.float32, device=device) * 0.01 + 0.001
    ).transpose(1, 2).contiguous(),
    "expert_norm_scale": torch.rand(E, H, dtype=torch.float32, device=device) * 0.1 + 0.95,
}


def old_sequence(packed, counts, max_rows, w13_split, w2_split):
    rows = E * max_rows
    hidden = H
    intermediate = I
    offsets = torch.arange(E, dtype=torch.int32, device=device) * max_rows
    max_m_tiles = (max_rows + 15) // 16
    q0 = torch.empty(rows, hidden, dtype=torch.uint8, device=device)
    s0 = torch.empty(rows, hidden // 32, dtype=torch.float32, device=device)
    quant_mxfp8_packed_bf16(packed.reshape(rows, hidden), q0, s0, counts, max_rows, hidden)
    tasks = []
    for n_tile in (intermediate // 64, hidden // 64):
        task = torch.empty((E * max_m_tiles * n_tile, 3), dtype=torch.int32, device=device)
        build_tasks(counts, E, max_m_tiles, n_tile, task)
        tasks.append(task)
    w13_tasks, w2_tasks = tasks
    w13_partial = torch.empty(w13_split * rows * intermediate, dtype=torch.float32, device=device)
    w13_out = torch.empty(rows, intermediate, dtype=torch.float32, device=device)
    w4a8_grouped_m16_n64_ksplit(
        q0, s0, weights["up_proj"], weights["up_scale"], counts, offsets, offsets,
        w13_tasks, w13_partial, w13_out, intermediate, hidden, w13_split, rows, False,
    )
    q1 = torch.empty(rows, intermediate, dtype=torch.uint8, device=device)
    s1 = torch.empty(rows, intermediate // 32, dtype=torch.float32, device=device)
    relu2_mxfp8_packed_noact(w13_out, q1, s1, counts, max_rows, intermediate)
    w2_partial = torch.empty(w2_split * rows * hidden, dtype=torch.float32, device=device)
    w2_out = torch.empty(rows, hidden, dtype=torch.float32, device=device)
    w4a8_grouped_m16_n64_ksplit(
        q1, s1, weights["down_proj"], weights["down_scale"], counts, offsets, offsets,
        w2_tasks, w2_partial, w2_out, hidden, intermediate, w2_split, rows, False,
    )
    row_experts = torch.arange(E, dtype=torch.int32, device=device).repeat_interleave(max_rows)
    normalized = torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device)
    route_rmsnorm_normalize_packed_bf16(
        w2_out, row_experts, weights["expert_norm_scale"], normalized,
        counts, max_rows, hidden, E, 1e-12,
    )
    return normalized.reshape(E, max_rows, hidden)


def make_counts(max_rows, pattern):
    counts = torch.zeros(E, dtype=torch.int32, device=device)
    if pattern == "empty":
        pass
    elif pattern == "uniform":
        counts[:] = max_rows // 3
    elif pattern == "random":
        counts[:] = torch.randint(0, max_rows + 1, (E,), device=device, dtype=torch.int32)
    elif pattern == "hot":
        counts[:4] = max_rows
        counts[4:] = 1
    elif pattern == "dense":
        counts[0] = max_rows
    return counts


for max_rows, w13_split, w2_split in ((16, 8, 4), (64, 16, 8)):
    packed = torch.randn(E, max_rows, H, dtype=torch.bfloat16, device=device) * 0.1
    for pattern in ("empty", "uniform", "random", "hot", "dense"):
        counts = make_counts(max_rows, pattern)
        ref = old_sequence(packed, counts, max_rows, w13_split, w2_split)
        got = w4a8_packed_expert_forward(
            packed, counts, weights["up_proj"], weights["up_scale"],
            weights["down_proj"], weights["down_scale"],
            weights["expert_norm_scale"], eps=1e-12,
            force_ksplit=True, ksplit_w13=w13_split, ksplit_w2=w2_split,
        )
        diff = (ref.float() - got.float()).abs()
        print(
            max_rows, pattern, "exact", torch.equal(ref, got),
            "max_diff", diff.max().item(),
            "mismatch", (ref != got).sum().item(), flush=True,
        )
        assert torch.equal(ref, got)
print("FUSED_KSPLIT_EXACT", flush=True)