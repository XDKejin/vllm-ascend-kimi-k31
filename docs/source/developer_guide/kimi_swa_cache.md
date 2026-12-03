# Kimi K3/K3.1 SWA DSpark in ModelRunner V2

K3 uses the existing K3.1 GQA drafter implementation. The target retains its
actual DCP partition; draft attention retains TP head sharding and uses a
replicated token sequence with local DCP=1. This integration adds no K3 V1 path.

## Cache layout

K3.1 retains its native paired SFA planner. MLA and indexer have separate,
contiguous cache planes with the same full-history block table. KDA groups
reuse only the MLA region. Platform block alignment must therefore make the
MLA page large enough for one complete recurrent checkpoint, without counting
the indexer page toward that requirement.

The existing BF16 SWA/indexer overlay remains enabled when the Mooncake pull
layout is supported and a draft K or V plane exactly matches one indexer plane.
Each draft layer uses two indexer slots. Target MLA/indexer and SWA acquire
disjoint active IDs from the shared BlockPool, so their live values do not
alias. Mismatched geometry and quantized indexer pages use private draft
storage. The optional independent draft pool retains its upstream capability
checks and fallback.

K3 has no indexer. Its target planner remains unchanged; GQA draft groups use
private contiguous K/V planes appended to the target backing. The planner
accounts for those planes when calculating the shared pool capacity. MLA
DSpark continues to use the existing mixed target/draft grouping.

For K3 SWA, worker-side page padding covers recurrent state without growing
the configured token block. Generic hybrid token-block alignment is skipped
only for this V2 path; K3.1 retains its native platform alignment.

Mooncake uses a common local prefix for both K3 and K3.1 GQA drafts. A deeper
target-only hit cannot represent missing draft or recurrent state; reconciling
the groups before remote lookup lets PD load that state instead of recomputing
the prompt on a decode worker.

SWA retains a separate sliding-window manager and can release expired window
blocks. V2 uses the configured cache block size for packed draft pages; kernel
block tables expand manager IDs to native attention pages. Verification widths
of three or seven retain their configured width. No fused MLA/indexer pages or
ReplaySSM reuse of indexer storage are introduced.

## Validation

Enable `enable_mega_kda_replayssm` on both PD roles. Recalculate block alignment
when TP, dtype or verification width changes. For the standard K3.1 BF16 TP8
geometry, a block size of 896 covers the complete recurrent page for both
speculative widths. TP4 with seven speculative tokens requires 1792.

Run the cache planner and worker tests in an installed vLLM/CANN environment:

```bash
pytest -q tests/ut/core/test_kv_cache_interface.py tests/ut/core/test_paired_sfa_cache.py \
  tests/ut/worker/test_paired_sfa_kv_cache.py tests/ut/worker/test_kimi_megamoe_v2.py
```

NPU acceptance covers K3 C8 MLA DSpark, K3 C8 SWA DSpark and K3.1 BF16 SWA
DSpark. Compare the same model, block size, DCP, speculative width, graph mode
and workload before and after integration. Record real prefill/decode outputs
separately from synthetic-cache decode performance. Check overlay eligibility,
cache offsets, contiguous planes, block counts and window recycling.
