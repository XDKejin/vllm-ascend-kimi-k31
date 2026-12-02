# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 DSA QSFA backed by the CANN DSL operator.

The DSL entry point is a Python function, so it is exposed as a torch custom op
to keep it capturable by the compiled graph. Arguments mirror the CANN
``kv_quant_sparse_flash_attention`` API; the LSE pair stays enabled because Kimi
trims trailing invalid candidates with it.

The DSL package resolves a prebuilt kernel variant by exact configuration
match, so the per-call query head count (``num_heads_q``) must be one of the
published values; a package build without the wanted variant fails at dispatch.
"""

import torch

_KIMI_DSA_HEAD_DIM_V = 512


@torch.library.custom_op("vllm_ascend::kimi_k31_qsfa_dsl", mutates_args=())
def kimi_k31_qsfa_dsl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    block_table: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    sparse_block_size: int,
    layout_query: str,
    layout_kv: str,
    sparse_mode: int,
    attention_mode: int,
    quant_scale_repo_mode: int,
    tile_size: int,
    rope_head_dim: int,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ops.kv_quant_sparse_flash_attention import kv_quant_sparse_flash_attention

    out, softmax_max, softmax_sum = kv_quant_sparse_flash_attention(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        sparse_block_size=sparse_block_size,
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_mode=sparse_mode,
        attention_mode=attention_mode,
        quant_scale_repo_mode=quant_scale_repo_mode,
        tile_size=tile_size,
        rope_head_dim=rope_head_dim,
        sinks=sinks,
        return_softmax_lse=True,
    )
    # torch.library.custom_op rejects returns that alias inputs or each other,
    # and the DSL kernel hands back two views of one shared softmax buffer.
    return out, softmax_max.clone(), softmax_sum.clone()


@kimi_k31_qsfa_dsl.register_fake
def _kimi_k31_qsfa_dsl_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    block_table: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    sparse_block_size: int,
    layout_query: str,
    layout_kv: str,
    sparse_mode: int,
    attention_mode: int,
    quant_scale_repo_mode: int,
    tile_size: int,
    rope_head_dim: int,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = query.new_empty((*query.shape[:-1], _KIMI_DSA_HEAD_DIM_V))
    # Softmax statistics are per query row; only the consumer's device-side read
    # uses them, so tracing only needs the rank.
    stats_shape = (1, int(query.shape[0]), int(query.shape[-2]))
    softmax_max = query.new_empty(stats_shape, dtype=torch.float32)
    softmax_sum = query.new_empty(stats_shape, dtype=torch.float32)
    return out, softmax_max, softmax_sum
