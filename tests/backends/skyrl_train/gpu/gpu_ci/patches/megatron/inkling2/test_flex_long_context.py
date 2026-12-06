"""Inkling2's FlexAttention at long context: the block mask built from per-block bounds
(``modules.packed_causal_block_mask``) and the dynamic-shape compile.

- The block mask keeps exactly the block pairs ``create_block_mask`` keeps, every pair it marks full passes
  ``mask_mod``, and no pair that passes falls in a skipped block (random packed layouts, padding, windows).
- Building the masks of a 256k-token layout takes well under a GiB (``create_block_mask`` evaluates every (q, kv)
  pair: ~40 GiB at 64k, an OOM past that).
- New lengths do not recompile FlexAttention (it used to compile once per padded length and, past the recompile
  limit, fall back to an eager kernel that materializes the [s, s] scores).

Run with:
uv run --isolated --extra dev --extra megatron pytest -s tests/backends/skyrl_train/gpu/gpu_ci/patches/megatron/inkling2/test_flex_long_context.py
"""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from megatron.core.packed_seq_params import PackedSeqParams  # noqa: E402
from torch.nn.attention.flex_attention import (  # noqa: E402
    create_block_mask,
    create_mask,
)

from skyrl.backends.skyrl_train.patches.megatron.inkling2 import modules  # noqa: E402

pytestmark = pytest.mark.megatron

BLOCK = modules.FLEX_BLOCK


def _mask_mod(seq, window):
    def mask_mod(b, h, q, kv):
        keep = (q >= kv) & (seq[q] == seq[kv])
        if window is not None:
            keep = keep & (q - kv < window)
        return keep

    return mask_mod


def _block_classes(bm) -> torch.Tensor:
    """``[nq, nkv]``: 0 skipped, 1 partial, 2 full."""
    nq = bm.kv_num_blocks.shape[-1]
    out = torch.zeros(nq, nq, dtype=torch.int8, device="cuda")
    for name, val in (("kv", 1), ("full_kv", 2)):
        num = getattr(bm, f"{name}_num_blocks")[0, 0]
        ind = getattr(bm, f"{name}_indices")[0, 0]
        for i in range(nq):
            out[i, ind[i, : num[i]].long()] = val
    return out


def _packed_layout(s: int, cuts) -> modules.SequenceLayout:
    cu = torch.tensor([0, *cuts, s], dtype=torch.int32, device="cuda")
    psp = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu
    )
    return modules.SequenceLayout(s, 1, torch.device("cuda"), psp)


@pytest.mark.parametrize("window", [None, 1024, 300, BLOCK, 1])
def test_block_mask_matches_create_block_mask(window):
    g = torch.Generator().manual_seed(0 if window is None else window)
    for _ in range(12):
        n = int(torch.randint(1, 24, (), generator=g)) * BLOCK
        n_cuts = int(torch.randint(0, 5, (), generator=g))
        cuts = sorted(set(torch.randint(1, n, (n_cuts,), generator=g).tolist()))
        real = int(torch.randint(max(1, n - 300), n + 1, (), generator=g))
        seq = torch.zeros(n, dtype=torch.long)
        for c in cuts:
            seq[c:] += 1
        seq[real:] = seq[:real].max() + 1  # padding: a trailing sequence of its own
        seq = seq.cuda()
        mask_mod = _mask_mod(seq, window)

        ref = _block_classes(create_block_mask(mask_mod, None, None, n, n, device="cuda"))
        got_bm = modules.packed_causal_block_mask(seq, window, mask_mod)
        got = _block_classes(got_bm)
        assert torch.equal(ref > 0, got > 0), "kept block pairs differ"

        dense = create_mask(mask_mod, None, None, n, n, device="cuda")[0, 0]
        expand = lambda m: m.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)  # noqa: E731
        assert not (dense & ~expand(got > 0)).any(), "a kept pair falls in a skipped block"
        assert dense[expand(got == 2)].all(), "a full block holds a masked pair"


def test_layout_block_mask_padding_and_unpacked():
    """``SequenceLayout.block_mask`` pads to ``flex_len`` (the padding attends only to itself) for packed and
    unpacked input."""
    for layout in (_packed_layout(1500, [700]), modules.SequenceLayout(1500, 1, torch.device("cuda"), None)):
        seq = layout._flex_seq_ids()
        assert seq.numel() == layout.flex_len and bool((seq[1:] >= seq[:-1]).all())
        for window in (None, 1024):
            bm = layout.block_mask(window)
            dense = create_mask(_mask_mod(seq, window), None, None, layout.flex_len, layout.flex_len, device="cuda")
            ref = create_block_mask(_mask_mod(seq, window), None, None, layout.flex_len, layout.flex_len, device="cuda")
            assert torch.equal(_block_classes(bm) > 0, _block_classes(ref) > 0)
            assert dense.any()


def test_long_context_block_mask_memory():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    layout = _packed_layout(256 * 1024, [100_000, 200_000])
    layout.block_mask(1024)
    layout.block_mask(None)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - base < 2**30


def test_new_lengths_do_not_recompile():
    from torch._dynamo.utils import counters

    heads, kv_heads, d, extent = 2, 1, 64, 1024

    def run(s):
        layout = _packed_layout(s, [s // 3])
        for window in (1024, None):
            q, k, v, rel = (
                (torch.randn(1, h, s, dim, device="cuda") * 0.3).to(torch.bfloat16).requires_grad_()
                for h, dim in ((heads, d), (kv_heads, d), (kv_heads, d), (heads, extent))
            )
            out, lse = modules.flex_core_attention(q, k, v, rel, layout, window)
            (out.float().square().sum() + lse.sum()).backward()

    run(3000)
    run(9000)  # the second length recompiles once with the length symbolic (automatic dynamic shapes)
    graphs = counters["stats"]["unique_graphs"]
    for s in (17_000, 33_000, 70_000):
        run(s)
    assert counters["stats"]["unique_graphs"] == graphs, "FlexAttention recompiled for a new length"
