# vLLM scalar diagnostics

vLLM v0.34.0 with GLM-5.3-Flash and DeepSeek-V4.1 support. The base image,
source revision, and package versions are pinned in PROVENANCE and Dockerfile.

Warning and error records from loggers returned by `vllm.logger.init_logger`
contain an event name and an allowlisted exception category. Engine execution
diagnostics also include request counts and a scheduled-token count. Log records
retain their severity, timestamp, and source location. Messages, arguments,
extra fields, exception traces, and stack traces are excluded before record creation.
Information logging without exception details retains its existing behavior.

Worker failure responses and engine execution exceptions use fixed messages.
Ordinary request logging is controlled separately by the serving configuration.
This policy covers Python loggers initialized by vLLM; native-library output and
other Python loggers have their own logging behavior.

## Patches

- `01-dsv41-supports-lora-wo-b.diff`: dsv41 supports lora wo b.
- `02-moe-lora-only-when-targeted.diff`: moe lora only when targeted.
- `03-cc-disable-uva.diff`: cc disable uva.
- `04-engram-cpu-gather.diff`: engram cpu gather.
- `05-engram-fast-gather.diff`: engram fast gather.
- `06-engram-peer-reads-kill-switch.diff`: engram peer reads kill switch.
- `07-error-sanitizer-linear-time.diff`: error sanitizer linear time.
- `08-cached-tokens-from-engine-only.diff`: cached tokens from engine only.
- `09-stop-and-bad-words-bounds.diff`: stop and bad words bounds.
- `10-detok-bounded-holdback.diff`: detok bounded holdback.
- `11-engine-add-rollback.diff`: engine add rollback.
- `12-mm-uuid-length-cap.diff`: mm uuid length cap.
- `13-media-fetch-public-ips-only.diff`: media fetch public ips only.
- `14-media-client-no-cookies.diff`: media client no cookies.
- `15-cc-explicit-copies.diff`: cc explicit copies.
- `16-engram-prestage-full-graph.diff`: engram prestage full graph.
- `17-lora-decoder-replay.diff`: lora decoder replay.
- `18-dp-global-prefill-cadence.diff`: dp global prefill cadence.
- `19-glm5next-mtp-quant-weight-mapper.diff`: glm5next mtp quant weight mapper.
- `20-glm5next-kda-fp8-projections.diff`: glm5next kda fp8 projections.
- `21-glm5next-kda-contiguous-slices.diff`: glm5next kda contiguous slices.
- `22-nixl-agent-thread-sync.diff`: nixl agent thread sync.
- `23-nixl-no-progress-thread.diff`: nixl no progress thread.
- `24-flashinfer-cc-pinned-workspace-check.diff`: flashinfer cc pinned workspace check.
- `25-class-admission-429.diff`: class admission 429.
- `26-mamba-mid-block-state-cache.diff`: mamba mid block state cache.
- `27-partial-hit-cow-defer.diff`: partial hit cow defer.
- `28-nixl-mamba-checkpoint-cut.diff`: nixl mamba checkpoint cut.
- `29-requery-connector-after-hybrid-reconcile.diff`: requery connector after hybrid reconcile.
- `30-admission-long-reject-all.diff`: admission long reject all.
- `31-onepass-prompt-checkpoint.diff`: onepass prompt checkpoint.
- `32-prefix-checkpoint-marker.diff`: prefix checkpoint marker.
- `33-mamba-aware-evict.diff`: mamba aware evict.
- `34-cpu-offload-host-alloc.diff`: cpu offload host alloc.
- `35-admission-host-tier-hits.diff`: admission host tier hits.
- `36-metadata-diagnostics.diff`: metadata diagnostics.

## Validation

`python3 tests/test_metadata_diagnostics.py -v` runs against the installed package
as part of the image build. It checks diagnostic emission, scalar counts, request
fields, token arrays, exception chains and notes, worker responses, and the first
logging handler's record. A source-only run uses `--source-root /path/to/patched/source`;
it executes the same function bodies with lightweight dependency substitutes.

Container logs, collector persistence, and exported telemetry require integration
validation with the built image; these unit tests cover the Python logging boundary.
