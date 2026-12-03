"""DecodeBenchSharedConnector: DecodeBenchConnector with intra-wave prefix
sharing for hybrid (FA + Mamba/KDA-align) KV layouts, e.g. Kimi K3.

Problem (root cause of the bs45/ISL131072 wave-split, 2026-11-25):
  DecodeBenchConnector's synchronous dummy-fill hash-registers the
  full-attention group's blocks, but the align-mode mamba (KDA) group's
  prompt blocks stay NULL and are never hash-registered. For hybrid models
  the scheduler's default lookup (get_computed_blocks) requires ALL groups
  to hit at a common boundary, so the hit collapses to
  min(FA_hit, mamba_hit=0) = 0. Identical concurrent requests therefore
  cannot share the FA prefix; each request holds a full ISL copy of the KV,
  the pool (18.59x of 132,608 tokens on the 0.91 run) cannot fit bs=45, and
  the run splits into waves -- with the tail requests preempted and then
  REALLY re-prefilled (the connector never re-fills after preemption),
  costing ~140 s of chunked prefill at 512-token chunks.

Fix:
  * supports_divergent_local_hybrid_hits = True -- the same capability
    MooncakeConnectorV2 exposes online. The scheduler then takes the
    FA-group local hit as-is (get_computed_blocks_for_connector) and lets
    this connector fill the suffix plus the (dummy) recurrent state, so
    identical requests share ONE prefix copy -- matching the online decode
    service where all requests hit the same externally-loaded prefix.
  * Re-fill (instead of really re-prefilling) requests that come back
    after preemption.

Verified on a CPU scheduler repro (hybrid FA + MambaSpec align):
  without fix: 6 identical reqs -> 6 disjoint block sets, 0% hit, wave split
  with fix:    6 identical reqs -> admitted in one step, 82% hit, 9 shared
               blocks of a 15-block union (dcp=1); 1 shared of 7 (dcp=8).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
    DecodeBenchConnectorWorker,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import MambaSpec, SlidingWindowSpec, iter_layer_specs

logger = init_logger("vllm.decode_bench_shared")

if TYPE_CHECKING:
    from vllm.v1.request import Request


class DecodeBenchSharedConnector(DecodeBenchConnector):
    """DecodeBenchConnector that supports hybrid prefix sharing."""

    # ReplaySSM must copy the synthetic loaded state after start_load_kv,
    # just as it does after a synchronous PD transfer.
    requires_mamba_state_copy_after_load = True

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        if self.connector_worker is not None:
            self.connector_worker = DecodeBenchSharedWorker(vllm_config, kv_cache_config)

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return True

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        coordinator = kv_cache_manager.coordinator
        if getattr(coordinator, "enable_partial_hash_hits", False) and any(
            isinstance(spec, SlidingWindowSpec)
            for group in kv_cache_manager.kv_cache_config.kv_cache_groups
            for spec in iter_layer_specs(group.kv_cache_spec)
        ):
            # A synthetic load restores private SWA windows even when their
            # local hit is shorter than MLA's. Upstream partial-tail trimming
            # only supports such divergent hits for Mamba. Share complete
            # scheduler pages instead, without changing production lookups.
            coordinator.enable_partial_hash_hits = False
            for manager in coordinator.single_type_managers:
                manager.cache_hit_alignment_tokens = coordinator._cache_hit_alignment_tokens
            logger.info(
                "Decode benchmark SWA prefix sharing: complete scheduler pages of %d tokens",
                coordinator._cache_hit_alignment_tokens,
            )

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        sched = self.connector_scheduler
        if (
            sched is not None
            and num_computed_tokens == 0
            and getattr(request, "num_preemptions", 0) > 0
            and request.request_id in sched._filled_requests
        ):
            # Preempted request: its KV blocks were freed. Upstream returns 0
            # here, which forces a REAL full-length chunked prefill (~140 s
            # for ISL=131k at 512-token chunks). Drop the once-only guard so
            # the request is dummy-refilled instead.
            sched._filled_requests.discard(request.request_id)
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if num_external_tokens:
            pending = self.connector_scheduler._pending_fills[request.request_id]
            selected = list(pending[0])
            for group_id, group in enumerate(self.connector_scheduler.kv_cache_groups):
                if any(
                    isinstance(spec, (MambaSpec, SlidingWindowSpec)) for spec in iter_layer_specs(group.kv_cache_spec)
                ):
                    # The FA local hit does not imply a hit in sparse groups.
                    # Fill their private retained window/checkpoints, including
                    # rows preceding the FA suffix boundary. Shared hits are
                    # already populated and must remain immutable.
                    selected[group_id] = [
                        block.block_id for block in blocks.blocks[group_id] if not block.is_null and block.ref_cnt == 1
                    ]
            pending = (tuple(selected), pending[1])
            self.connector_scheduler._pending_fills[request.request_id] = pending
            logger.info(
                "Decode benchmark fill: request=%s local_tokens=%d external_tokens=%d blocks_per_group=%s",
                request.request_id,
                request.num_tokens - 1 - num_external_tokens,
                num_external_tokens,
                tuple(len(ids) for ids in pending[0]),
            )


class DecodeBenchSharedWorker(DecodeBenchConnectorWorker):
    """Fill only allocated rows of typed, possibly padded cache components.

    MLA, indexer and GQA views can expose several 128-token kernel pages per
    manager block. KDA state tensors are also block-indexed. Rewriting a whole
    tuple component would corrupt other requests and overlapping cache groups.
    """

    def __init__(self, vllm_config, kv_cache_config):
        super().__init__(vllm_config, kv_cache_config)
        self.num_blocks = kv_cache_config.num_blocks

    def register_kv_caches(self, kv_caches):
        super().register_kv_caches(kv_caches)
        for group_id, names in self.group_to_layers.items():
            for name in names:
                if name not in kv_caches:
                    raise ValueError(f"Missing benchmark cache: {name}")
                cache = kv_caches[name]
                components = (cache,) if isinstance(cache, torch.Tensor) else cache
                if not isinstance(components, (tuple, list)) or not components:
                    raise ValueError(f"Unsupported benchmark cache: {name}")
                for tensor in components:
                    if (
                        not isinstance(tensor, torch.Tensor)
                        or tensor.ndim == 0
                        or tensor.shape[0] % self.num_blocks
                        or tensor.shape[0] < self.num_blocks
                    ):
                        raise ValueError(f"Cache {name} has no integral manager-block axis")
            sample = kv_caches[names[0]]
            sample = (sample,) if isinstance(sample, torch.Tensor) else sample
            logger.info(
                "Decode benchmark cache: group=%d layers=%d manager_blocks=%d sample=%s shapes=%s strides=%s",
                group_id,
                len(names),
                self.num_blocks,
                names[0],
                [tuple(t.shape) for t in sample],
                [t.stride() for t in sample],
            )

    def _fill_blocks(self, group_idx, block_ids, num_tokens):
        if not block_ids:
            return
        if min(block_ids) <= 0 or max(block_ids) >= self.num_blocks:
            raise ValueError(f"Invalid benchmark manager block IDs: {block_ids}")
        mean, std = (0.0, 0.0) if group_idx in self._zero_fill_group_ids else (self.fill_mean, self.fill_std)
        for name in self.group_to_layers[group_idx]:
            cache = self.kv_caches[name]
            components = (cache,) if isinstance(cache, torch.Tensor) else cache
            for tensor in components:
                units = tensor.shape[0] // self.num_blocks
                # Slice the typed component, preserving its physical page
                # stride and the other owners' bytes in the same allocation.
                for block_id in block_ids:
                    rows = tensor.narrow(0, block_id * units, units)
                    if std:
                        rows.normal_(mean=mean, std=std)
                    else:
                        rows.fill_(mean)
