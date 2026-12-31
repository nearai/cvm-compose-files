# SGLang v1.0.1 with request validation and log redaction

The image uses `lmsysorg/sglang` v1.0.1 (source `48602b70`), pinned by digest.
It includes request validation, request-content redaction and media input controls.
The patches are model-independent.

`apply-patches.py` requires a clean checkout at the pinned revision. It verifies each patch
against `SERIES` and applies the patches in file-name order.

| Patch | What it does |
|---|---|
| 01-rid-abort-exact-match | an abort matches the exact rid; `<rid>_<n>` children are reached only for an rid the worker does not own |
| 02-request-content-log-redaction | logs and error texts show media URLs, data: URLs, base64, schemas and tool values by kind and length only; logged exceptions show their type and stack frames, no message |
| 03-log-redaction-more-sites | applies 02 to the grammar, tool-call parser, chat serving and diffusion download log lines; host names in fetch errors show as `<host>` |
| 04-session-params-validation | 400 on a `session_params` field of the wrong type |
| 05-expert-distribution-needs-recorder | the `*_expert_distribution_record` routes answer 400 when no recorder is configured |
| 06-token-id-vocab-bound | 400 on caller token ids outside `[0, vocab_size)`, ids beyond 64 bits included |
| 07-send-weights-group-validation | the weight-send calls return an error for an unknown or empty group name or a wrong port count |
| 08-transcription-upload-cap | `/v1/audio/transcriptions` reads uploads in chunks and answers 413 above `--audio-transcription-max-file-size-mb` (default 25, 0 turns the cap off) |
| 09-media-local-paths-opt-in | both servers refuse `file://` URLs and server paths in media inputs unless `SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1` or `--allow-local-media-files` |
| 10-diffusion-operator-only-request-fields | sglang-diffusion answers 400 to `perf_dump_path`, `profile`, `profile_all_stages`, `upscaling_model_path` and `frame_interpolation_model_path` in requests unless `SGLANG_DIFFUSION_ALLOW_REQUEST_DEBUG_FIELDS=1` |
| 11-embedding-request-order | generation models reject embedding requests before conversion or tokenization; multimodal limits count only non-`None` list entries |
| 12-redact-object-repr-addresses | free text and media decode errors replace Python object representations containing memory addresses with `<object>` |
| 13-video-inputs-opt-in | video and media-container inputs and helpers require `SGLANG_ALLOW_VIDEO_INPUTS=1`; the video encoder package is optional at import |
| 14-transcription-endpoint-gating | `POST /v1/audio/transcriptions` and `WS /v1/realtime` require a registered transcription adapter and a positive (or unset) `audio` entry in `--limit-mm-data-per-request` |
| 15-upload-names-by-request-id | sglang-diffusion stores uploaded media as `<request id>_<index>` with a known media extension; no other part of the uploaded name is kept |
| 16-log-redaction-new-paths | applies 02 to further log lines and error texts of audio input, rerank, chat, responses and Anthropic serving, tool-call parsers, disaggregation, scheduler and diffusion pipelines, and rewrites log records so that a logged exception shows as its type name, `exc_info` as stack frames and type names, and the text of the exception being handled is replaced by its type name |

Upstream v1.0.1 itself covers credential redaction, the admin key on weight, LoRA, memory and
profiling routes of both servers, sampling parameter and logprob bounds, speculative grammar
pruning, server-computed multimodal cache identities and public-address-only diffusion media URLs.
`tests/test_admin_routes.py` checks that those routes answer 403 on a server without an admin key.

Defaults this image sets, which differ from stock v1.0.1: the values in 04-07 are rejected; 09
refuses local media paths; 08 caps transcription uploads at 25 MB; 10 refuses the operator-only
request fields; 11 rejects embedding requests on generation models; 13 disables video inputs;
14 rejects transcription requests on models without a transcription adapter or with `audio: 0`;
15 names stored diffusion uploads by request id. The Rust server is off (`SGLANG_RUST_SERVER=0`):
the patches cover the Python server.

## Packages

`requirements.txt` pins nltk 3.10.4 and defusedxml 0.7.1 by hash.
The build uninstalls the optional Python video packages `av`, `imageio-ffmpeg`, `moviepy`,
`opencv-python-headless` and `PyNvVideoCodec`, pins `linux-libc-dev` to 6.8.0-163.163 and purges the
nine system FFmpeg 6 packages. It checks that those five modules, `ffmpeg`/`ffprobe` binaries, and
`libav*`/`libsw*` shared libraries are absent under `/usr`, `/opt` and `/sgl-workspace`, and that
`torchcodec` imports with no FFmpeg backend. The image omits the Nsight EFA sampler binaries,
Cargo registry cache and radix-tree crate build files. It builds no Rust code.

## Tests

The image includes `test-cpu.sh` and `tests/` under `/usr/share/nearai/sglang-v1.0.1-secure-r2/`.
The script runs five CPU checks.

1. Credential redaction in `tests/test_credential_redaction.py`.
2. Request-content and object representation redaction in `tests/test_request_content_log_redaction.py`.
3. Admin routes, request validation and diffusion media, request-field and upload-name rules in
   `tests/test_admin_routes.py`, `tests/test_request_validation.py` and
   `tests/test_diffusion_media_and_request_fields.py`.
4. Upstream unit tests, run with the three opt-ins above on the patched checkout and on a copy
   with the patches reverted. It fails when the patched tree collects fewer tests or a test fails
   only there, apart from one named test whose server setting the opt-in overrides. A test that
   fails on both does not fail the script, so read the reported counts. Some tests fetch Hugging
   Face configs over the network.
5. The upstream multimodal and serving tests again with every opt-in unset, compared the same way.
   There a failure only on the patched tree is accepted when it is the refusal of a video input or
   of a local file path, or one of two named tests that load a local path.
