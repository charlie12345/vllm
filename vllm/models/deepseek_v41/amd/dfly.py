# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 DFly2 drafter on ROCm.

The draft modules (latent MQA over the shared target context, attentive and hidden
correction, MTP fusion, weight loading) are the NVIDIA implementation's; three pieces
are NVIDIA-only and are replaced here:

- sparse attention over the gathered draft context: FlashMLA's sparse forward becomes
  the Triton BF16 sparse MLA kernel, which takes the same per-token index lists (``-1``
  entries masked) and the per-head attention sink;
- the decoder layer base: the ROCm DeepSeek-V4.1 decoder layer, so the draft MoE and
  mHC seams run the same ROCm paths as the target;
- the final mHC post-mix: ``MHCPostOp`` (platform-dispatched) instead of TileLang.
"""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.mhc import MHCPostOp
from vllm.models.deepseek_v41.nvidia import dfly as _dfly
from vllm.v1.attention.ops.xpu_mla_sparse import triton_bf16_mla_sparse_interface

from .model import DeepseekV4DecoderLayer


class DFlyContext(_dfly.DFlyContext):
    def attend(
        self, q: torch.Tensor, sink: torch.Tensor, *, block: bool
    ) -> torch.Tensor:
        width = self.query_width if block else 1
        batch, dim = q.shape[0] // width, q.shape[2]
        keys = self.indices[:batch]
        if not block:
            keys = keys[:, : self.context_width]
        indices = keys[:, None, :].expand(-1, width, -1).reshape(q.shape[0], 1, -1)
        # The context rows hold the whole 512-wide latent (RoPE included), so there
        # is no separate positional slice: block_dpe=0.
        out, _, _ = triton_bf16_mla_sparse_interface(
            q.contiguous(),
            self.kv[:batch].view(-1, 1, dim),
            indices.contiguous(),
            dim**-0.5,
            dim,
            block_dpe=0,
            attn_sink=sink,
        )
        alive = (indices >= 0).any(-1).unsqueeze(-1)
        return torch.where(alive, out, 0)


class DFlyAttention(_dfly.DFlyAttention):
    def __init__(self, vllm_config: VllmConfig, prefix: str, **kwargs):
        _dfly.DFlyMLA.__init__(self, vllm_config, prefix)
        self.context = DFlyContext(vllm_config)


class DFlyDecoderLayer(DeepseekV4DecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        hf = vllm_config.model_config.hf_config
        super().__init__(
            vllm_config,
            prefix,
            topk_indices_buffer=torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                hf.index_topk,
                dtype=torch.int32,
            ),
        )
        attn_prefix = f"{prefix}.attn"
        # The replacement reads target KV and owns no paged cache. Remove the
        # parent attention's registrations before the runner discovers caches.
        context = vllm_config.compilation_config.static_forward_context
        for name in tuple(context):
            if name == attn_prefix or name.startswith(f"{attn_prefix}."):
                del context[name]
        self.attn = DFlyAttention(vllm_config, attn_prefix)


class DFlyModel(nn.Module):
    def __init__(self, config: VllmConfig, prefix: str):
        super().__init__()
        hf = config.model_config.hf_config
        self.hc_mult = hf.hc_mult
        self.query_width = hf.dfly_config["block_size"]
        self.embed_tokens = None
        self.layers = nn.ModuleList(
            [
                DFlyDecoderLayer(config, prefix=f"{prefix}.layers.{i}")
                for i in range(hf.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(hf.hidden_size, eps=hf.rms_norm_eps)
        self.mhc_post = MHCPostOp()
        self.mtp_fusion = _dfly.DFlyFusion(hf, f"{prefix}.mtp_fusion")
        self.hidden_correction = _dfly.DFlyHiddenCorrection(
            config, f"{prefix}.hidden_correction"
        )
        source = hf.dfly_config["attentive_correction"]["source_layer"]
        self.hidden_correction.attention.context = self.layers[source].attn.context

    def forward(self, input_ids, positions, inputs_embeds):
        # Expanded here, as on NVIDIA: the layer's 2-D first-layer path needs the
        # folded hc_attn_fn_broadcast, which only the target's loader builds.
        hidden = inputs_embeds.unsqueeze(1).repeat(1, self.hc_mult, 1)
        residual = post = res = pre = None
        for layer in self.layers:
            hidden, residual, post, res, pre = layer(
                hidden, positions, input_ids, pre, post, res, residual
            )
        hidden = self.mhc_post(hidden, residual, post, res)
        return self.final_norm(torch.ops.vllm.hc_collapse_triton(hidden, pre))


class DFlyDeepseekV41DraftModel(_dfly.DFlyDeepseekV41DraftModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_config
        self.model = DFlyModel(vllm_config, f"{prefix}.model" if prefix else "model")
        self.lm_head = None
        self.logits_processor = _dfly.LogitsProcessor(self.config.vocab_size)
        self.logits_processor.use_all_gather = True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(weights)
