# Kimi K3/K3.1 SWA DSpark cache in ModelRunner V2

K3 and K3.1 use the same planner in
`vllm_ascend/models/kimi_k3/swa_cache.py`. K3.1 contributes an indexer
component to each corresponding full-history MLA page.

## Capacity and ownership

For a scheduler block containing `B` tokens, compute native payloads before
padding:

```text
MLA_complete = MLA_payload + indexer_payload  # indexer_payload = 0 for K3
C = align(max(MLA_complete, KDA_payload, SWA_payload))
P = max(MLA_layer_count, largest_KDA_group, largest_SWA_group) * C
num_blocks = available_memory // P
```

Alignment preserves 32-byte kernel component addresses and the native static
C8 PA_NZ page geometry. The indexer is included before the maximum; it is
never added to `C` or `P` afterwards.

For 24 MLA, 69 KDA and 5 identical SWA layers, the groups contain 24 complete
MLA pages, 23/23/23 KDA pages and 5 SWA pages. The K3.1 MLA group has 48
component names but still occupies 24 physical layer slots. All roles use one
BlockPool and its reserved null ID. Different groups acquire disjoint live
IDs. Once an ID is freed, another group can reuse its whole padded page.

The MLA manager retains full history under the actual target DCP partition.
KDA groups retain their existing state/checkpoint policies. The SWA group
retains the sliding-window manager, so it can free pages outside the window.
The draft uses local DCP=1, and its manager block size equals
`cache_config.block_size` for BF16 and C8. Kernel block tables still expand
manager IDs to the backend's native kernel pages. The old V2
`dspark_swa_block_size` and `k31_draft_separate_pool` settings do not select
alternate layouts. Verification configured for seven tokens still uses seven.

## Views, copying and transfer

Each physical layer slot contains `num_blocks` padded pages of size `C`.
KDA and SWA views start at the same slot bases as MLA, but use different live
IDs. For K3.1, every native 128-token kernel page contains:

```text
[MLA payload][indexer key][indexer scales, if present][alignment padding]
```

MLA and its indexer share the same full-history ID. The indexer offset is
relative to each kernel page; no global indexer region or draft reuse of
indexer slots remains in this path. K3 keeps its native FlashMLA or static
C8 PA_NZ layout through the same planner and view dispatcher.

Cache writes preserve the leading page stride. Copy-on-write copies each
complete physical layer page once, including its state bytes, so overlapping
MLA/indexer/SWA interpretations cannot overwrite a later copy's source.
Mooncake V2 pull transfers retain component offsets and physical strides;
producer and consumer capacities may differ.

The original BF16 DCP `PA_KR_BSND` fast path requires tightly packed MLA pages
without indexer bytes. Shared pages use the existing compatibility path when
that ABI cannot represent the physical stride. This path prepares a contiguous
cache pair and can increase memory traffic. K3.1 BF16 DCP throughput and graph
capture must therefore be measured on NPU with the new layout. Packed C8
operators may also require contiguous input preparation.

## Validation

The standalone tests execute production planning/view helpers with NumPy
storage and do not require torch or CANN:

```bash
python tests/ut/test_kimi_swa_cache_logic.py
python tests/ut/test_kimi_gqa_unification_logic.py
python tests/ut/test_kimi_swa_pd_logic.py
```

They cover capacity, KDA as the largest payload, re-planning, pipeline
projection, BF16/C8 views, cross-page writes, cache reuse, overlapping block
copies and PD component metadata. The 100k capacity fixtures use the report's
simplified one-block-per-KDA-group assumption; production admission still
uses the actual state/checkpoint policy.

The PD script audit, including the P DCP1 to D DCP8 transfer checks and the
distinction between steady decode capacity and startup admission, is in
[kimi_swa_pd_audit.md](kimi_swa_pd_audit.md).

In an installed vLLM/torch/CANN environment, run the corresponding unit tests:

```bash
pytest -q tests/ut/core/test_kv_cache_interface.py tests/ut/core/test_paired_sfa_cache.py \
  tests/ut/attention/test_indexer.py tests/ut/device/test_device_op.py \
  tests/ut/worker/test_paired_sfa_kv_cache.py tests/ut/worker/test_v2_dummy_padding.py
```

NPU acceptance must cover both models, BF16/C8, target DCP=1/8 with draft
DCP=1, eager/FULL graph, standalone/PD, prefill/decode mixing, partial
rejection and window-boundary recycling. Compare outputs with the same
weights and sampling configuration, and record page size, group sizes,
block count, accuracy and throughput. Local NumPy checks do not establish
NPU accuracy, operator stride support or graph correctness.
