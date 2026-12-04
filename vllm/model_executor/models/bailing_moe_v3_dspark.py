# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ling v3 (BailingMoeV3) MLA/MoE draft model for DSpark speculative decoding.

Supports standalone / namespaced DSpark bundles such as
`AQ-MedAI/LingSante-3.1-flash-MXFP4-DSpark` (`LingV3ForCausalLMDSparkMLA`):
  * 3 non-causal MLA + 512E/top-8 MoE decoder layers (BF16 attention, router,
    norms, shared experts; Humming W4A16 uint4 group-64 routed experts)
  * Context projection from target aux layers (`target_proj` + `target_norm`)
    written directly into each draft layer's MLA latent KV cache
  * Shared target `word_embeddings` (`mask_token_id` embedded via vocab) and
    shared target `lm_head`
  * Vanilla low-rank Markov head (`markov_w1`, `markov_w2`) and optional
    acceptance confidence head (`confidence_head.proj`, input = hidden + markov)
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.bailing_moe_v3 import (
    BailingMoeV3MLAAttention,
    BailingMoeV3MoE,
)
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import get_draft_quant_config, maybe_prefix
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


class LingV3DSparkDecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config,
        quant_config,
        layer_id: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.self_attn = BailingMoeV3MLAAttention(
            config,
            quant_config=quant_config,
            layer_id=layer_id,
            prefix=f"{prefix}.self_attn",
            cache_config=vllm_config.cache_config,
            non_causal_multi_token_decode=True,
        )
        self.mlp = BailingMoeV3MoE(
            config,
            quant_config=quant_config,
            layer_id=layer_id,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        attn_output = self.self_attn(hidden_states, positions)
        hidden_states, residual = self.post_attention_layernorm(attn_output, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class LingV3DSparkModel(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.quant_config = get_draft_quant_config(vllm_config)
        hidden_size = int(config.hidden_size)
        eps = float(getattr(config, "rms_norm_eps", 1e-6))

        target_layer_ids = (
            getattr(config, "dspark_target_layer_ids", None)
            or getattr(config, "target_layer_ids", None)
            or []
        )
        self.num_context_features = len(target_layer_ids)
        assert self.num_context_features > 0, (
            "LingV3DSparkModel requires non-empty target_layer_ids"
        )

        # Shared with the target model's word_embeddings by load_dspark_model.
        self.embed_tokens: nn.Module | None = None

        self.target_proj = ReplicatedLinear(
            self.num_context_features * hidden_size,
            hidden_size,
            bias=False,
            return_bias=False,
            quant_config=None,
            prefix=maybe_prefix(prefix, "target_proj"),
        )
        self.target_norm = RMSNorm(hidden_size, eps=eps)

        self.layers = nn.ModuleList(
            [
                LingV3DSparkDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    quant_config=self.quant_config,
                    layer_id=i,
                    prefix=maybe_prefix(prefix, f"layers.{start_layer_id + i}"),
                )
                for i in range(int(config.num_hidden_layers))
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=eps)

        markov_rank = int(getattr(config, "markov_rank", 256))
        draft_vocab_size = int(
            getattr(config, "draft_vocab_size", None) or config.vocab_size
        )
        markov_quant_method = None
        if (
            os.environ.get("VLLM_STRIX_MARKOV_W8", "1") == "1"
            and markov_rank % 32 == 0
        ):
            try:
                from vllm_strix.quant.w8 import StrixInt8LMHeadMethod

                markov_quant_method = StrixInt8LMHeadMethod()
            except ImportError:
                pass
        self.markov_head = DSparkMarkovHead(
            int(config.vocab_size),
            draft_vocab_size,
            markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
            quant_config=None,
            quant_method=markov_quant_method,
        )
        self.confidence_head: DSparkConfidenceHead | None = None
        if getattr(config, "enable_confidence_head", True):
            with_markov = bool(getattr(config, "confidence_head_with_markov", True))
            input_dim = hidden_size + (markov_rank if with_markov else 0)
            self.confidence_head = DSparkConfidenceHead(
                input_dim,
                prefix=maybe_prefix(prefix, "confidence_head"),
                bias=True,
                with_markov=with_markov,
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None
        return self.embed_tokens(input_ids)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.target_norm(self.target_proj(hidden_states))

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Project target context into each draft layer's MLA latent KV cache.

        `context_states` is already projected & normalized by `combine_hidden_states`
        and bypasses each layer's `input_layernorm`, matching SGLang's
        `LingV3ForCausalLMDSparkMLA.write_target_hidden_kv`.
        """
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            if attn.fused_qkv_a_proj is not None:
                # Project only the trailing KV latent rows (576 vs 2112).
                kv_weight = attn.fused_qkv_a_proj.weight[attn.q_lora_rank :]
                kv = F.linear(context_states, kv_weight)
            else:
                assert attn.kv_a_proj_with_mqa is not None
                kv = attn.kv_a_proj_with_mqa(context_states)[0]
            kv_c, k_pe = kv.split(
                [attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1
            )
            kv_c_normed = attn.kv_a_layernorm(kv_c.contiguous())
            k_pe = k_pe.unsqueeze(1).contiguous()
            _, k_pe = attn.rotary_emb(
                context_positions, torch.empty_like(k_pe), k_pe
            )
            slot_mapping = (
                context_slot_mapping[i]
                if isinstance(context_slot_mapping, (list, tuple))
                else context_slot_mapping
            )
            if slot_mapping is None:
                continue
            mla = attn.mla_attn.mla_attn
            mla.impl.do_kv_cache_update(
                kv_c_normed,
                k_pe,
                mla.kv_cache,
                slot_mapping,
                mla.kv_cache_dtype,
                mla._k_scale,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        )
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, positions, residual)
        if residual is not None:
            hidden_states, _ = self.norm(hidden_states, residual)
        else:
            hidden_states = self.norm(hidden_states)
        return hidden_states


class LingV3DSparkForCausalLM(nn.Module):
    speculator_config_class = DSparkSpeculatorConfig

    has_own_embed_tokens = False
    has_own_lm_head = False
    draft_id_to_target_id = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.is_bundled = (
            getattr(self.config, "dspark_bundle_format", None)
            == "namespaced_safetensors"
        )
        start_layer_id = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = LingV3DSparkModel(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=maybe_prefix(prefix, "model"),
        )
        # Shared with the target model by load_dspark_model.
        self.lm_head: nn.Module | None = None
        draft_vocab_size = int(
            getattr(self.config, "draft_vocab_size", None) or self.config.vocab_size
        )
        self.logits_processor = LogitsProcessor(draft_vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.combine_hidden_states(hidden_states)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [
            layer.self_attn.mla_attn.mla_attn.layer_name
            for layer in self.model.layers
        ]

    def get_draft_attn_causal(self) -> list[bool]:
        return [False] * len(self.model.layers)

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.lm_head is not None
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.compute_logits(hidden_states)

    def compute_draft_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.lm_head is not None
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()
        unexpected: list[str] = []

        # Detect whether routed expert params live under `experts.routed_experts.`
        # or directly under `experts.`.
        expert_sub = "experts"
        for k in params_dict:
            if ".mlp.experts.routed_experts." in k:
                expert_sub = "experts.routed_experts"
                break

        stacked_mappings = (
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
            (".fused_qkv_a_proj", ".q_a_proj", 0),
            (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
        )
        expert_projections = {
            "gate_proj": ("w13", "w1"),
            "up_proj": ("w13", "w3"),
            "down_proj": ("w2", "w2"),
        }
        num_experts = int(self.config.num_experts)

        def load_param(
            name: str,
            tensor: torch.Tensor,
            shard_id: int | tuple[int, str] | None = None,
        ) -> bool:
            param = params_dict.get(name)
            if param is None:
                return False
            weight_loader: Callable[..., None] = getattr(
                param, "weight_loader", default_weight_loader
            )
            if shard_id is None:
                weight_loader(param, tensor)
            elif isinstance(shard_id, int):
                weight_loader(param, tensor, shard_id)
            else:
                weight_loader(
                    param, tensor, name, expert_id=shard_id[0], shard_id=shard_id[1]
                )
            loaded_params.add(name)
            return True

        for orig_name, weight in weights:
            name = orig_name
            if self.is_bundled:
                if not name.startswith("dspark."):
                    continue
                name = name.removeprefix("dspark.")
            elif name.startswith("dspark."):
                name = name.removeprefix("dspark.")

            if name.startswith("confidence_head.") and self.model.confidence_head is None:
                continue
            if name == "final_layernorm.weight":
                name = "norm.weight"
            name = name.replace(".attention.", ".self_attn.")
            name = f"model.{name}"

            # Routed experts: O(1) parse of `model.layers.{l}.mlp.experts.{e}.{proj}.{suffix}`
            prefix_part, sep, tail = name.partition(".mlp.experts.")
            if sep:
                expert_str, proj, suffix = tail.split(".", 2)
                if (
                    not expert_str.isdecimal()
                    or int(expert_str) >= num_experts
                    or proj not in expert_projections
                ):
                    unexpected.append(orig_name)
                    continue
                stem, shard = expert_projections[proj]
                mapped = f"{prefix_part}.mlp.{expert_sub}.{stem}_{suffix}"
                if not load_param(mapped, weight, (int(expert_str), shard)):
                    unexpected.append(orig_name)
                continue

            handled = False
            for param_suf, weight_suf, stacked_shard_id in stacked_mappings:
                if weight_suf in name:
                    mapped = name.replace(weight_suf, param_suf)
                    if load_param(mapped, weight, stacked_shard_id):
                        handled = True
                        break
            if handled:
                continue

            if not load_param(name, weight):
                unexpected.append(orig_name)

        optional_suffixes = (".k_scale", ".v_scale", ".q_scale", ".prob_scale")
        loaded_ids = {id(params_dict[n]) for n in loaded_params}
        missing = sorted(
            n
            for n, p in params_dict.items()
            if id(p) not in loaded_ids and not n.endswith(optional_suffixes)
        )
        # Also report all alias names pointing to loaded parameters so vLLM's
        # loader weight-tracking sees every duplicate reference as loaded.
        loaded_params = {
            n for n, p in params_dict.items() if id(p) in loaded_ids
        }
        if unexpected or missing:
            raise ValueError(
                "LingV3DSparkForCausalLM checkpoint mismatch: "
                f"unexpected={unexpected[:20]}, missing={missing[:20]}"
            )
        return loaded_params
