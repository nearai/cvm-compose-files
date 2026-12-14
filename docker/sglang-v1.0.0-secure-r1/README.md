# SGLang v1.0.0 with request validation and log redaction

Stock `lmsysorg/sglang` v1.0.0 (source 168f85b3), pinned by digest, with exact-rid aborts,
request-content log redaction, request validation, and the sglang-diffusion media URL and
request-field policy. It carries no model-specific patches. Upstream numbers are sgl-project/sglang
pull requests and name where a patch comes from.

`apply-patches.py` refuses any tree other than a clean 168f85b3 checkout, checks every patch against
`SERIES`, and applies the patches in `SERIES` order.

| patch | what it does | origin |
|---|---|---|
| 01-rid-abort-exact-match | an abort matches the exact rid; `<rid>_<n>` children are reached only for an rid the worker does not own | NEAR |
| 02-request-content-log-redaction | logs and error texts show media URLs, data: URLs, base64, schemas and tool values by kind and length only; logged exceptions show their type and stack frames, no message | NEAR |
| 03-log-redaction-more-sites | applies 02 to the grammar, tool-call parser, chat serving and diffusion download log lines; host names in fetch errors show as `<host>`; the native generate path logs the exception type only | NEAR |
| 04-media-local-paths-opt-in | image, audio and video inputs accept http(s) and data: inputs; `file://` URLs and server paths get a 400, decided without probing the path, unless `--allow-local-media-files` or `SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1` | NEAR |
| 05-session-params-validation | 400 on a `session_params` field of the wrong type | #41535, extended |
| 06-expert-distribution-needs-recorder | the `*_expert_distribution_record` routes answer 400 when no recorder is configured | #49358 |
| 07-send-weights-group-validation | the weight-send calls return an error for an unknown or empty group name or a wrong port count | #42093, extended |
| 08-transcription-upload-cap | `/v1/audio/transcriptions` reads uploads in chunks and answers 413 above `--audio-transcription-max-file-size-mb` (default 25, 0 turns the cap off) | #43915 |
| 09-diffusion-media-public-urls-only | sglang-diffusion fetches client image and video URLs only over http(s) from public addresses: every resolved address is checked, connections go only to checked addresses (the next one when one is unreachable), each redirect is checked, one timeout covers resolution, connection attempts and response headers, and proxy settings are not read; the loaders read files the server saved itself (the input save dir, `sglang_*` temp dirs) and other local paths only with `SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1`; `SGLANG_DIFFUSION_ALLOW_PRIVATE_MEDIA_URLS=1` drops the address check | NEAR |
| 10-diffusion-operator-only-request-fields | sglang-diffusion answers 400 to `perf_dump_path`, `profile`, `profile_all_stages`, `upscaling_model_path` and `frame_interpolation_model_path` in requests unless `SGLANG_DIFFUSION_ALLOW_REQUEST_DEBUG_FIELDS=1` | NEAR |
| 11-token-id-vocab-bound | 400 on caller token ids outside `[0, vocab_size)`, ids beyond 64 bits included, on every route that takes token ids (`/generate`, `/encode`, `/v1/completions`, `/v1/embeddings`, `/v1/classify`, `/v1/score`); with multimodal input, caller ids are bounded before the processor runs and may also use the model's declared image, video and audio token ids, and the ids the processor writes are not bounded | NEAR |

The image also has these protections from upstream SGLang v1.0.0, which need no patch: redaction of the
access keys and the TLS key password from server info, logs, launch command and crash dumps (#48518);
sampling bounds and chat output-limit handling (#44047); `top_logprobs` / `logprobs` bounded by the
vocab size (#49414); 400 on `logprob_start_len < -1` (#49758); pruning of a speculative draft branch
whose token the grammar rejects (#48117); and multimodal cache identities computed by the server from
the encoder inputs, with caller `mm_hashes` and item hashes kept as hints only (#47120).

Admin routes follow `auth_levels.json`. The `admin_force` routes (for example `/start_profile`,
`/pause_generation`, `/load_lora_adapter`) answer 403 without `--admin-api-key` and need it as the
bearer token with it. The `admin_optional` routes (for example `/abort_request` and `/flush_cache`) are
open when no key is set, need `--api-key` when only that is set, and need `--admin-api-key` when it is set.

## Defaults
The image changes these defaults of stock v1.0.0:
- Local media paths and `file://` URLs for image, audio and video inputs are refused, in the server and
  in the sglang-diffusion loaders; `--allow-local-media-files` or `SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1`
  allows them (04, 09).
- `/v1/audio/transcriptions` answers 413 above 25 MB; `--audio-transcription-max-file-size-mb` sets the
  cap and 0 turns it off (08).
- sglang-diffusion answers 400 to `perf_dump_path`, `profile`, `profile_all_stages`,
  `upscaling_model_path` and `frame_interpolation_model_path` in requests;
  `SGLANG_DIFFUSION_ALLOW_REQUEST_DEBUG_FIELDS=1` allows them (10).
- sglang-diffusion fetches client media only from public http(s) addresses;
  `SGLANG_DIFFUSION_ALLOW_PRIVATE_MEDIA_URLS=1` drops the address check (09).
- Caller token ids outside `[0, vocab_size)` get a 400 (11).
- Aborts match the exact rid (01); invalid `session_params`, expert-distribution and weight-send calls
  answer with an error (05-07).
- `SGLANG_RUST_SERVER=0` is set, so the Python server runs; the patches cover the Python server only.

Packages: nltk 3.10.3 and defusedxml 0.7.1 from a hash-pinned `requirements.txt`. The base carries
`linux-libc-dev` 6.8.0-151.151, which the build checks. The image removes the two Nsight EFA sampler
binaries, the cargo registry cache and the radix-tree crate's build files; it builds no Rust code.

## Tests
`test-cpu.sh` runs on CPU inside the built image:
1. request-content log redaction (`tests/test_request_content_log_redaction.py`);
2. the upstream unit tests that 01 and 03 add or edit, and upstream's admin-auth, server-info,
   server-args and crash-dump tests;
3. request validation: `tests/test_request_validation.py` and the upstream unit tests of the
   validation behaviour;
4. the sglang-diffusion media URL policy and operator-only request fields
   (`tests/test_diffusion_media_and_request_fields.py`) and the sglang-diffusion unit tests around them;
5. the upstream mem_cache, managers, entrypoints, constrained, multimodal and function_call suites;
   a failure not listed in `tests/stock-v100-known-failures.txt` fails the script, and the script fails
   when that file is missing. The file lists the failures of the same suites run in the unpatched base
   image. This step needs network access (some tests fetch Hugging Face configs) and runs with `SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1`,
   because some upstream tests read local files.

The image carries `test-cpu.sh` and `tests/` under `/usr/share/nearai/sglang-v1.0.0-secure-r1/`.
