# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 DFly2 kernels on ROCm against torch references: the FP8 target
context gather and the sparse MLA over the gathered draft context."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="DeepSeek-V4.1 DFly2 ROCm path"
)

E4M3 = torch.float8_e4m3fn


def _decode_rows(cache: torch.Tensor, block_size: int, record: int) -> torch.Tensor:
    """Decode every row of a paged FP8 DeepSeek-V4 KV cache on the CPU: [rows, 512]."""
    c = cache.cpu()
    blocks = c.shape[0]
    out = torch.zeros(blocks, block_size, 512)
    for b in range(blocks):
        page = c[b].reshape(-1)
        for s in range(block_size):
            if record == 528:
                row = page[s * 528 : (s + 1) * 528]
                vals = row[:512].view(E4M3).float()
                scales = torch.exp2(row[512:528].float() - 127).repeat_interleave(32)
                out[b, s] = vals * scales
            else:
                row = page[s * 576 : (s + 1) * 576]
                vals = row[:448].view(E4M3).float()
                sc = page[block_size * 576 + s * 8 : block_size * 576 + s * 8 + 7]
                out[b, s, :448] = vals * torch.exp2(sc.float() - 127).repeat_interleave(
                    64
                )
                out[b, s, 448:] = row[448:576].view(torch.bfloat16).float()
    return out.reshape(blocks * block_size, 512)


def _random_cache(blocks: int, block_size: int, record: int, gen: torch.Generator):
    page = block_size * 528 if record == 528 else block_size * 584
    page_padded = (page + 575) // 576 * 576  # vLLM pads pages to the 576 B alignment
    cache = torch.zeros(blocks, page_padded, dtype=torch.uint8)
    for b in range(blocks):
        for s in range(block_size):
            if record == 528:
                vals = (torch.randn(512, generator=gen) * 2).to(E4M3).view(torch.uint8)
                cache[b, s * 528 : s * 528 + 512] = vals
                cache[b, s * 528 + 512 : s * 528 + 528] = torch.randint(
                    120, 130, (16,), generator=gen, dtype=torch.uint8
                )
            else:
                vals = (torch.randn(448, generator=gen) * 2).to(E4M3).view(torch.uint8)
                cache[b, s * 576 : s * 576 + 448] = vals
                tail = torch.randn(64, generator=gen).bfloat16().view(torch.uint8)
                cache[b, s * 576 + 448 : s * 576 + 576] = tail
                base = block_size * 576 + s * 8
                cache[b, base : base + 7] = torch.randint(
                    120, 130, (7,), generator=gen, dtype=torch.uint8
                )
    return cache


@pytest.mark.parametrize("record", [584, 528])
def test_gather_context_matches_decoded_cache(record):
    from vllm.models.deepseek_v41.nvidia.ops.dfly import gather_dfly_context

    gen = torch.Generator().manual_seed(0)
    block_size, blocks, batch, width = 64, 12, 3, 32
    raw = _random_cache(blocks, block_size, record, gen)
    # As vLLM allocates it: [num_blocks, block_size, record] over 576 B-padded pages.
    cache = raw.cuda().as_strided(
        (blocks, block_size, record), (raw.shape[1], record, 1)
    )
    decoded = _decode_rows(raw, block_size, record)
    table = torch.stack(
        [torch.randperm(blocks, generator=gen)[:4] for _ in range(batch)]
    ).int()
    anchors = torch.tensor([200, 70, 150], dtype=torch.int32)
    active = torch.tensor([True, True, False])
    topk = torch.randint(-1, 220, (8, width), generator=gen, dtype=torch.int32)
    source_rows = torch.tensor([5, 2, 0], dtype=torch.int32)
    for window in (False, True):
        out = torch.zeros(batch, 64, 512, dtype=torch.float32, device="cuda")
        idx = torch.full((batch, 64), -7, dtype=torch.int32, device="cuda")
        gather_dfly_context(
            cache,
            table.cuda(),
            block_size,
            topk.cuda(),
            source_rows.cuda(),
            anchors.cuda(),
            active.cuda(),
            out,
            idx,
            offset=8,
            width=width,
            window=window,
        )
        for r in range(batch):
            for c in range(width):
                pos = anchors[r] - width + c if window else topk[source_rows[r], c]
                lb = int(pos) // block_size
                ok = (
                    bool(active[r])
                    and 0 <= pos < anchors[r]
                    and 0 <= lb < table.shape[1]
                )
                got_i = int(idx[r, 8 + c])
                if not ok:
                    assert got_i == -1
                    continue
                assert got_i == r * 64 + 8 + c
                ref = decoded[int(table[r, lb]) * block_size + int(pos) % block_size]
                torch.testing.assert_close(out[r, 8 + c].cpu(), ref, rtol=0, atol=0)


def _sparse_mla_reference(q, kv, indices, scale, sink):
    tokens, heads, dim = q.shape
    out = torch.zeros(tokens, heads, dim)
    for t in range(tokens):
        sel = indices[t, 0]
        sel = sel[(sel >= 0) & (sel < kv.shape[0])]
        if sel.numel() == 0:
            continue
        keys = kv[sel.long(), 0].float()
        logits = q[t].float() @ keys.t() * scale  # [heads, n]
        m = torch.maximum(logits.max(-1).values, sink)
        p = torch.exp(logits - m[:, None])
        den = p.sum(-1) + torch.exp(sink - m)
        out[t] = (p / den[:, None]) @ keys
    return out


def test_triton_sparse_mla_with_sink_matches_reference():
    from vllm.v1.attention.ops.xpu_mla_sparse import triton_bf16_mla_sparse_interface

    gen = torch.Generator().manual_seed(1)
    tokens, heads, dim, rows, topk = 12, 32, 512, 2000, 768
    q = (torch.randn(tokens, heads, dim, generator=gen) * 0.3).bfloat16()
    kv = (torch.randn(rows, 1, dim, generator=gen) * 0.3).bfloat16()
    indices = torch.randint(
        -1, rows, (tokens, 1, topk), generator=gen, dtype=torch.int32
    )
    indices[3, 0, :] = -1  # a token with no keys
    sink = torch.randn(heads, generator=gen)
    out, _, _ = triton_bf16_mla_sparse_interface(
        q.cuda(),
        kv.cuda(),
        indices.cuda(),
        dim**-0.5,
        dim,
        block_dpe=0,
        attn_sink=sink.cuda().contiguous(),
    )
    ref = _sparse_mla_reference(q, kv, indices, dim**-0.5, sink)
    alive = (indices >= 0).any(-1).squeeze(-1)
    torch.testing.assert_close(
        out.float().cpu()[alive], ref[alive], rtol=2e-2, atol=2e-3
    )
