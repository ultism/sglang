"""MUSA TileLang LPLB solver tests."""

import pytest
import torch

from sglang.test.ci.ci_register import register_musa_ci

register_musa_ci(est_time=120, suite="nightly-test-1-gpu-musa", nightly=True)

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="MUSA device not available",
)


def _metadata_from_physical(phy2log, num_logical):
    phy2log = torch.tensor(phy2log, dtype=torch.int64)
    slots = [[] for _ in range(num_logical)]
    for physical, logical in enumerate(phy2log.tolist()):
        slots[logical].append(physical)
    max_copies = max(len(items) for items in slots)
    log2phy = torch.full((num_logical, max_copies), -1, dtype=torch.int64)
    num_valid = torch.zeros(num_logical, dtype=torch.int64)
    for logical, physical in enumerate(slots):
        num_valid[logical] = len(physical)
        log2phy[logical, : len(physical)] = torch.tensor(physical)
    return phy2log, log2phy, num_valid


def _make_metadata(num_logical=4, replicated=0, copies=3):
    return _metadata_from_physical(
        list(range(num_logical)) + [replicated] * (copies - 1), num_logical
    )


def _make_solver(num_gpus=2, num_logical=4, replicated=0, copies=3):
    from sglang.srt.eplb.lplb_solver import LPLBSolver

    phy2log, log2phy, num_valid = _make_metadata(
        num_logical=num_logical, replicated=replicated, copies=copies
    )
    return LPLBSolver(
        phy2log=phy2log.musa(),
        log2phy=log2phy.musa(),
        num_gpus=num_gpus,
        ep_group=None,
        logical_to_all_physical_map_num_valid=num_valid.musa(),
    )


def _reference_prob(solver, global_counts):
    from sglang.test.kernels.lplb import solve_ipm_torch_reference

    counts_norm = global_counts / global_counts.sum().clamp(min=1.0)
    t1 = counts_norm[solver.log_single.cpu()]
    b1 = counts_norm[solver.log_replicated.cpu()]
    b2 = -(solver.B1.cpu() @ t1).flatten()
    b = torch.cat([b1, b2])
    A_full = solver._A_full.cpu().clone()
    A_full[:, -1] = b - solver._A_base_row_sum.cpu()
    x = solve_ipm_torch_reference(A_full, b, solver.c_vec.cpu())
    phy_prob = torch.zeros(
        solver.num_single + solver.num_red_phy + 1, dtype=torch.float32
    )
    phy_prob[solver.phy_replicated.cpu()] = x[: solver.num_red_phy].clamp(min=0)
    phy_prob[solver.phy_single.cpu()] = t1
    indices = solver.log2phy.cpu().clone()
    indices[indices < 0] += solver.num_single + solver.num_red_phy + 1
    return phy_prob[indices]


def test_lplb_pipeline_matches_torch_reference():
    solver = _make_solver()
    for counts in ([120, 30, 25, 20], [1000, 10, 10, 10], [5, 5, 5, 5]):
        global_counts = torch.tensor(counts, dtype=torch.float32)
        expected = _reference_prob(solver, global_counts)
        actual = solver._solve(global_counts.musa()).cpu()
        assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-4)


def test_lplb_large_shape_matches_torch_reference():
    # 256 logical experts, 272 physical slots (16 redundant), 16 EP ranks.
    # This exercises the largest NC/NV shape used by the 17-slot EPLB layout.
    from sglang.srt.eplb.lplb_solver import LPLBSolver

    phy2log = list(range(256)) + list(range(16))
    phy2log, log2phy, num_valid = _metadata_from_physical(phy2log, 256)
    # SGLang pads the fan-out to physical_capacity (272) in
    # ExpertLocationMetadata, so the solver sees 272 columns.
    padded = torch.full((256, 272), -1, dtype=torch.int64)
    padded[:, : log2phy.shape[1]] = log2phy
    log2phy = padded
    solver = LPLBSolver(
        phy2log=phy2log.musa(),
        log2phy=log2phy.musa(),
        num_gpus=16,
        ep_group=None,
        logical_to_all_physical_map_num_valid=num_valid.musa(),
    )
    global_counts = torch.rand(256, dtype=torch.float32) * 100 + 1
    expected = _reference_prob(solver, global_counts)
    actual = solver._solve(global_counts.musa()).cpu()
    assert torch.allclose(actual, expected, atol=2e-3, rtol=1e-4)


def test_dispatch_probability_matches_torch_reference():
    from sglang.kernels.ops.lplb.musa_solver import dispatch_probability
    from sglang.test.kernels.lplb import dispatch_probability_torch_reference

    solver = _make_solver()
    prob = solver._solve(
        torch.tensor([120, 30, 25, 20], dtype=torch.float32, device="musa")
    )
    logical_to_physical = solver.log2phy.cpu().to(torch.int32)
    for n in (1, 7, 128, 4097):
        topk_ids = torch.randint(0, 4, (n,), dtype=torch.int32)
        random_vals = torch.rand(n, dtype=torch.float32)
        expected = dispatch_probability_torch_reference(
            topk_ids, prob.cpu(), logical_to_physical, random_vals
        )
        actual = dispatch_probability(
            topk_ids.musa(), prob, logical_to_physical.musa(), random_vals.musa()
        ).cpu()
        assert torch.equal(actual, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))