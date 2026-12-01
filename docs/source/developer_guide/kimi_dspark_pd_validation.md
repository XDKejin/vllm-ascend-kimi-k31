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

K3.1 BF16 uses block/interleave=768; both C8 cases retain 1664.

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

### 2026-12-01: make the lease visible to Docker and queue all cases

The initial job exited with 137 at 17:24:45 Asia/Shanghai before cache
initialization. The supplied qrun-guard broadcast identifies its exact
container and timeout command. Docker events confirm the same exit time;
container memory counters show no OOM kill. Do not classify this as an
attention or cache failure.

The launcher now assigns QRUN_JOB_ID, QRUN_ASSIGNED_CARDS and runtime device
IDs through Docker exec environment flags. It also waits up to 120 seconds
for assigned devices to have no running processes, because the scheduler
reserves cards without inspecting physical occupancy. This check does not
terminate other workloads. The container timeout subtracts that waiting
time from its budget. Guard acceptance still needs a new live attempt.

The versioned prepare_kimi_dspark_pd.py and validate_kimi_dspark_pd.py
helpers create separate case directories from the site's launch templates.
They retain manifests, complete request/response pairs and P/D metrics, test
1664/2048 boundaries, 100000-token prompts, repeated prefixes, four concurrent
requests and reversed request order. Each successful case releases its lease.
K3.1 BF16 explicitly uses block/interleave=768 as requested. C8 uses 1664;
SWA verification uses seven tokens in both models. All cases enable the
existing MegaKDA ReplaySSM path and use a 4096-token prefill batch.

The shared SWA planner now logs available bytes, padded page bytes, physical
layer slots, allocator stride, block count, allocated bytes and target DCP.
These are startup diagnostics; they do not change allocation behavior.
The 28 standalone planner, view and PD regression tests passed. Changed
Python files passed Ruff checks. Full pre-commit hooks remain unavailable
in the serving image.

Queued jobs:

| Case | Job |
| --- | --- |
| K3 C8 MLA retry | 1b2a3c4a203f48ad |
| K3 C8 SWA | da74e03b23fd44bb |
| K3.1 BF16 SWA, block 768 | 584a4d6d79de4e89 |

Logs are under /home/q00948745/start/validation_20261201, separated by case
and run directory. Results are pending until these jobs execute.

### 2026-12-01: strengthen reference and BF16 boundary checks

The HTTP client now uses each case block size when choosing boundary inputs,
including 768-token boundaries for K3.1. It compares a short DSpark sequence
with sixteen fresh one-token target prefill decisions, and compares direct
P-side eager generation with D-side graph generation at short and window
crossing lengths. These are explicit checks in addition to repeated and
concurrent outputs; all actual NPU results are still pending.

### 2026-12-01: match lease ownership to container ownership

All three retries exited with 137 within 20–30 seconds, before cache
initialization. Docker environment flags alone did not resolve guard
recognition. Their leases belonged to uid 0 while the compute container's
verified owner label is p00979900 (uid 20003). The guard broadcast attributes
the workload to that container owner.

When invoked by root, the launcher now reads the actual owner label and
uses runuser to submit through that account. The normal Docker policy
wrapper verifies container ownership and the scheduler records the real
submitting uid. This preserves normal queue ordering and lease validation.
No scheduler state or guard policy is changed. Live confirmation is pending.

### 2026-12-01: resolve runtime imports and the four-rank BF16 topology

The owner-matched jobs passed guard enforcement and reached model startup.
Both K3 cases then failed importing MegaKDA: the image's CANN DSL 0.8.4 lacks
the reinterpret export required by its installed operator sources. The
existing isolated DSL 0.8.0 at
/home/p00979900/var/k3_panchao_validation/dsl080 passes both ReplaySSM
operator import/signature checks when placed first on PYTHONPATH. Use a
PD_ENV_FILE sourced after CANN setup for these validation cases; do not
replace the global CANN installation. Import checks were run as a module
to avoid tools/bisect shadowing Python's standard library.

K3.1 rejected TP4/DCP4 before creating workers because its BF16 validator
allowed only TP8/DCP8. Its sharded indexer, candidate exchange and SFA merge
already use the actual DCP group size. Admit matching TP4/DCP4 in addition
to TP8/DCP8; retain BF16, RunnerV2, PCP1/PP1 and matching draft TP checks.
Add positive four/eight-rank and negative topology regressions. Native
four-rank correctness remains subject to the queued request tests.

The owner-aware Docker policy also propagates the job tag to cancellation
helpers. Exclude the helper's own PID from tagged-process cleanup so it
can finish the TERM/KILL sequence and let the next lease start cleanly.

Validation: production BF16 topology validators passed CPU checks for TP4/DCP4 and TP8/DCP8, rejected mismatched and unsupported groups. A tagged CPU cleanup test terminated its worker while preserving the helper and unrelated process. Changed Python files passed Ruff; bash syntax and diff checks passed. Full pre-commit initialization failed fetching actionlint due to a GitHub connection reset.

### 2026-12-01: skip vision profiling for the text validation matrix

With DSL 0.8.0 selected, K3 MLA prefill started and registered 97 pool blocks
(5020434432 bytes per rank). Its groups were 24 target plus 3 causal draft
layers, followed by three groups of 23 KDA layers. Decode instead exhausted
HBM during the vision encoder's profiling all-gather (526 MiB allocation,
262 MiB free). At that stage its 87.71 GiB load footprint still includes
both ND and NZ KDA projections. The existing post-profile ND release had
not yet run. This is a profiling failure before PD requests.

These tests exercise text prompts only. Prepare them with the existing
language-model-only option, which skips vision tower weights and encoder
profiling. Keep ReplaySSM and its existing post-profile weight release.
No cache planner or weight-lifetime code changes are needed for this retry.
This matrix does not validate multimodal inputs.

### 2026-12-01: retain the decode template's profiling budget

The text-only MLA retry (8f0c82a6d8c04980) initialized prefill with 126 blocks
and 6521389056 registered bytes per rank. Decode passed encoder skipping but
ran out of HBM in the 4096-token text dummy run, before the existing ND KDA
projection release. Its model load footprint was 86.87 GiB per rank.

Only expand the prefill token budget to 4096. Retain the site's 512-token
decode budget, sufficient for four requests with verification widths three
or seven. Long PD inputs are processed on prefill. Record both budgets in
case.json. Cache planning and production weight lifetime remain unchanged.
The retry must still pass graph capture, PD transfer and the complete request
suite, including 100000-token input.

The isolated full format.sh ci run at 6dfeedb2b completed with failures in
existing Ruff formatting/E501, prohibited import re, two symbolic shape
checks in csrc/torch_binding_meta.cpp, missing shellcheck and offline
gitleaks setup. Codespell, typos, clang-format, markdownlint and actionlint
passed. Formatter changes affected twelve files outside this iteration's
changed files and were not applied to the serving checkout. The full log is
/home/q00948745/start/validation_20261201/format_ci_latest.log.
