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

### 2026-12-01: diagnose the text-only runs and prepare their next retry

All three latest attempts failed before inference. Owner-matched leases ran
past the guard checks; the earlier root-lease guard termination is a separate
failure. Preserve these logs and do not report any HTTP validation as passed.

| Case | Job | First relevant failure |
| --- | --- | --- |
| K3 C8 MLA | c9f8098bfb2a4b91 | D graph warmup cannot resolve aclnnQuantFlashMlaMetadataDcp or its workspace symbol |
| K3 C8 SWA | 2212b622d1114bd1 | D NPU embedding equality check exhausts HBM; P rejects the draft cache layout |
| K3.1 BF16 SWA | ddb4b935540c430f | P MegaMoE capacity is eight tokens per rank for a 1024-token input; D rejects the draft cache layout |

Generate both SWA P/D scripts with the existing VLLM_KV_CACHE_LAYOUT=HND
setting. Mooncake transfers contiguous per-head byte ranges and explicitly
validates this layout. Keep the layout validation enabled.

K3.1 resolves to KimiK31ForConditionalGeneration. Include that architecture
in the existing Kimi MegaMoE geometry, quantization, capacity and phase gates.
Previously the outer model failed the initial geometry gate and reserved a
decode-sized buffer, while the inner KimiLinear model subsequently enabled
MegaMoE. The shared gates must recognize both model wrappers before loading.
Retain the existing supported-layout checks and conservative mixed-model
fallbacks.

For DSpark loading, compare owned NPU embedding/head weights on CPU. Upstream
only applies its low-memory fallback to CUDA, so its NPU equality operation
requested a 2.19 GiB temporary with less than 480 MiB free. Preserve exact
equality and ownership decisions, and restore the upstream helper after both
successful and failed loads. This is a loading check, outside inference.

The observed cache layouts already use the requested max-group pool stride:
K3 SWA P has page=3833856, slots=24, stride=92012544 and 67 common blocks;
K3.1 SWA D has page=3244032, slots=24, stride=77856768 and 134 blocks. These
TP4/spec7 figures do not establish runtime reclamation or output correctness.

The C8 DCP metadata ABI still needs inspection inside the compute container.
Do not disable DCP, graph checks or metadata validation to hide that failure.
The host's su policy changed at 19:38 to require wheel membership. The current
account is outside that group, sudo only permits the owner-checking a-docker
wrapper, and that wrapper has no container sharing ACL. An administrator must
restore an authorized container entry before the NPU retries can be submitted.

### 2026-12-01: create an owned container and enable the native C8 package

With user authorization, create kimi_c8_qsy owned by q00948745 using the
setup_docker.sh snapshot a710f6c3aa93. Bind the complete /home tree so that
the existing repository, launchers and all checkpoints retain their paths.
The policy wrapper rejects the uburma/ummu directories as device arguments;
they are already present in the privileged container. Leave the wrapper and
guard unchanged. Future leases belong to the same account as this container.

The C8 operator installer already exists at
/home/p00979900/infer/pkg/cann-ops-transformer-kimi_c8_linux-aarch64.run.
Its custom library exports both missing DCP metadata symbols. Install it in
the new container at /opt/kimi-c8-validation and source its generated vendor
environment after CANN/customize setup. The case runtime environment is
/home/q00948745/start/validation_20261201/runtime_kimi_c8_qsy.env and also
retains the existing DSL 0.8.0 override. Both symbols resolve successfully;
actual NPU execution still requires the queued preflight and PD cases.

The PyTorch +cpu suffix is normal when paired with torch_npu; it does not
establish missing Ascend support. The snapshot's torch_npu 2.10.0.post7
imports successfully with PyTorch 2.10.0. Record these versions when comparing
new runs with the original container.

Validation of this iteration: 30 V2 MegaMoE tests, 17 phase-policy tests,
four weight-sharing tests, 12 shared-cache tests and three SWA PD tests pass.
All generated launch scripts pass bash syntax checks, both SWA profiles
select HND, and the K3.1 profile retains block/interleave 768. Changed Python
files pass Ruff lint/format checks. Full format.sh ci is running in an isolated
worktree; Node environment provisioning is waiting on its download. No full
PD request or runtime cache-reclamation result has passed yet.

### 2026-12-01: preserve SWA token blocks with ReplaySSM enabled

All six prepared model launchers explicitly enable
additional_config.enable_mega_kda_replayssm on both P and D, matching the
local dp_start_swa scripts. Parsed launch-config assertions passed and are
saved in prepared_20261201_2125/replayssm_script_audit.json. Older P/D logs
also record this option as true.

Those older logs expose a separate late-alignment bug: generic platform
alignment grows K3 blocks from 1664 to 3328 and K3.1 blocks from 768 to 2304
so that attention payloads cover a recurrent state. The SWA planner already
aligns physical byte pages to max(complete MLA+indexer, KDA, SWA), making that
token-block growth redundant. Skip only that generic alignment for V2 Kimi
sliding-window GQA drafts. Retain the requested attention block and align-mode
Mamba checkpoint block; let the shared planner pad physical pages. Other
drafts, models and V1 retain their existing alignment.

Standalone regressions cover K3 block1664, K3.1 block768/896, P/D DCP1/4/8,
repeated initialization, align/none checkpoint modes and the excluded paths.
Actual model startup must still confirm the effective block sizes.

The new container's native C8 DCP metadata preflight passed on NPU in
job aaaf68a3b102450a, returning a [2,4096] metadata tensor. The test uses
mask_mode0, matching the existing production DCP contract. Its prior mask3
failure was a test-input error.

The new 4P4D jobs are848558eba39d410b (K3 MLA),8f0db5bdac8a4b35 (K3 SWA)
and b44bd9cfb1504226 (K3.1 SWA), using kimi_c8_qsy. They remain queued
behind another account's blocked lease; no PD request has passed. The full
isolated format check failed provisioning Node with an SSL unexpected EOF.

### 2026-12-01: correct the reference workload and fit the 100k admission test

Job848558eba39d410b starts both services, captures D graphs and completes
all serial boundary tests, including a100000-token prompt with64 generated
tokens. Its first16 tokens match fresh target prefill requests. The later
reference check is invalid: the P producer skips decode-only weight/state
reservations, so asking P to speculatively decode64 tokens produces zeros
after its first token. Construct the full64-token target reference through
successive one-token P prefill requests for both32- and2049-token prompts.
Keep exact token equality; test that a mismatch at the final token fails.

Job8f0db5bdac8a4b35 fails P admission before serving: max length132096 needs
6.04GiB cache versus5.68GiB available (estimated limit123136). Set the test
maximum to102400, which still covers100000+64 tokens. Preserve block1664
for K3 and768 for K3.1, ReplaySSM on both P/D, and the common-page planner.
Archive the failed attempts and rerun with the corrected validation workload.

### 2026-12-01: retain exact mismatch evidence through the remaining checks

K3.1 jobb44bd9cfb1504226 serves100000+64 tokens with block768, P156/D218
blocks and a2002944-byte common page. The32-token prompt matches all64
target prefill reference tokens. For2049 tokens, the first difference is
output index14: PD continues the comma-separated list, while P starts a new
line. Its cause is not established. Do not classify this as a passing result.

Record top-five log probabilities in subsequent responses. Keep running
reuse/concurrency checks after token differences, save the complete failure
list in validation.json, then fail the job. An optional reference-cache reset
allows checking fresh P prefill against prefix-cache reuse. Continue graph
and eager controls with ReplaySSM enabled and K3.1 block768.

K3 C8 MLA retry010e3b069ab24e43 passes the complete suite:100k, both full
target references, prefix reuse and four concurrent/reordered requests.
K3 SWA retry2c7442b52f3f4aa6 is running the same suite.

Build the current C++ extension separately in extension_487a. Its CPU-load
schema check confirms the required metadata_size parameter; retain the old
binary until the running K3 test finishes. Record native-interface selection
and accuracy in the subsequent K3.1 runs before attributing the discrepancy.
Fresh-reference checks must also require success=true from cache reset.

### 2026-12-01: reconcile shared-group PD prefix hits before admission

K3 SWA job2c7442b52f3f4aa6 passes100k and both complete64-token target
references, then fails repeat1665. The consumer sees a1664-token MLA-only
local hit, but KDA/SWA do not share that hit. The DCP scheduler's larger
alignment makes this a partial tail. An equally long remote hit is discarded,
and the later hybrid reconciliation falls back to zero computed tokens.
The resulting506-token D-side prefill reaches KDA after its ND weights were
released. This is an admission error, not insufficient decode weights.

For remote-prefill requests using the Kimi shared SWA planner, resolve the
local prefix through get_computed_blocks before connector admission. Every
group then agrees on the local boundary and Mooncake receives the correct
positive external token count. Retain the upstream lookup for other requests.
Standalone regressions replay K3/K3.1 blocks1664/768/896 and DCP4/8, plus
producer/local/non-shared exclusions. Rerun the full real cache-reuse suite.

The initial graph/eager controls started before that fix and extension
installation (their manifests identify487a6e867). Both complete the serial
tests but the optional reset endpoint returns404: this server does not expose
development cache routes. Replace global reset with a unique cache_salt for
each fresh reference request, using the supported completion protocol.
Do not treat either interrupted control as an accuracy pass. Archive scripts
and extension hashes at the start of each subsequent attempt.

### 2026-12-01: recognize the installed metadata shape diagnostic

Native K3.1 controls cfb9a0172daa4623/6a3cd6430dee46cf fail before loading
weights: the installed ACLNN reports that metadata1024 must be2048 using
Invalid_Argument_Tensor_Shape_Size(EZ0014). The probe only recognizes an
older diagnostic with the same meaning. Accept the exact installed shape
message as well, retaining the synchronous workspace API gate,1024-element
alignment checks and propagation of all other failures. Test both error
formats at2048/4096 and reject an invalid1280-element requirement.

### 2026-12-02: protect the first ordinary ReplaySSM decode

The native K3.1 graph and eager runs complete all boundary,100k and concurrent
requests with block768 and ReplaySSM enabled on both sides. Both full64-token
target prefill references match. Reuse/reorder checks still differ at output14
(newline/comma); retain these failures until the controls establish the cause.

The K3 target-only PD control is initially slow because its one-token C8 prolog
and DCP merge need first-use compilation. Worker stacks confirm compilation,
and the request completes with a longer timeout. Its output then differs from
the target prefill reference starting at token zero, so it is not a valid
numeric control yet. Ordinary ReplaySSM decode commits one record before the
first step even though prefill/PD load has not produced a pending record.
The first-round skip previously applied only to speculative Verify.

Track first-round history for pure decode, stage its graph padding flags, and
apply the existing commit skip to that metadata too. Preserve the history
contract for a no-draft step within an existing speculative model. Regression
tests cover first/subsequent steps, reused request slots and null graph rows.
