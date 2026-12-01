# Kimi DSpark PD validation on a shared eight-card host

## Test matrix

All cases use one qrun-next eight-card lease, TP4 prefill with DCP1, and TP4
decode with DCP4. Only devices assigned by the scheduler are visible. Logs
and request results are retained separately for every case and attempt.

| Case | Target | Draft | MLA cache | Verify tokens |
| --- | --- | --- | --- | --- |
| K3 C8 MLA DSpark | `/home/models/Kimi-K3-C8-112E` | `/home/z00940086/Kimi-K3-DSpark-Block5` | C8 | 3 |
| K3 C8 SWA DSpark | `/home/models/Kimi-K3-C8-112E` | `/home/q00948745/swa_dspark` | C8 | 7 |
| K3.1 BF16 SWA DSpark | `/home/models/Kimi-k31-112-expert-megakda` | `/home/q00948745/swa_dspark` | C16 | 7 |

The SWA checkpoint contains five Qwen3 GQA layers with a 2048-token window
and 16 KV heads. Its trained block width is eight; the configured verifier
width is seven. The MLA checkpoint contains three full-attention layers.

## Acceptance evidence

Record the source commit, model configurations, complete P/D/proxy logs,
qrun job ID, request/response JSON, speculative acceptance metrics and KV
capacity metrics. Cover short inputs, 1664-token block and 2048-token window
boundaries, repeated prefixes, concurrent and reordered requests, and KV
recycling after requests finish. Compare deterministic outputs across repeated
requests and graph/eager execution where available.

SWA must use one BlockPool with a distinct sliding-window group and common
padded layer pages. The pool stride is the largest physical group, rather
than the sum of target and draft group sizes. K3.1 includes its indexer in
each complete MLA page before choosing the common page size. The TP8 report's
958464-byte page is not an expected constant for these TP4 runs.

## Iterations

### 2026-12-01: allow the four-rank C8 decode topology

The existing 4P4D launch selected DCP4, but the C8 configuration validator
accepted only DCP1/8. C8 query planning, native operator arguments and PD
partitioning already pass the actual DCP world size. Accept DCP4 while
retaining the 1664-token interleave and PD block-size checks for every
distributed C8 decode configuration.

Extend configuration regression tests to accept DCP4, reject unsupported
DCP3, and enforce the native page contract for both DCP4 and DCP8. Extend
the causal attention partition/LSE reference test to four and eight ranks.
Actual NPU acceptance remains pending until the queued jobs run; this change
does not by itself establish native operator or PD correctness.

The initial K3 C8 MLA job is `cc5771c4bab2452c`. Its existing startup log is
available through `qrun-next logs`, with P/D logs under
`/home/q00948745/start/prefill/logs` and `decode/logs`.

Validation: the production validator and causal attention partition/LSE
reference passed CPU checks for DCP4 and DCP8. Ruff lint and formatting
passed for the changed Python files. `bash format.sh ci` could not run its
hooks because pre-commit is absent from the serving image. NPU and PD results
will be recorded after the scheduler grants the lease.
