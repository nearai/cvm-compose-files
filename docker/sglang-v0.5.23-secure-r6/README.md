# SGLang v0.5.23 with request validation and log redaction

The image uses `lmsysorg/sglang` v0.5.23 (source `297e54fd`), pinned by digest.
It includes request validation, credential and request-content redaction, and media input
controls. The patches are model-independent.

`apply-patches.py` requires a clean checkout at the pinned revision. It verifies each patch
against `SERIES` and applies the patches in file-name order. Numbers in the origin column
refer to pull requests in `sgl-project/sglang`.

| Patch | What it does | Origin |
|---|---|---|
| 01-rid-abort-exact-match | an abort matches the exact rid; `<rid>_<n>` children are reached only for an rid the worker does not own | NEAR |
| 02-credential-redaction | server info, scheduler state, dumps and `ServerArgs` output show credentials redacted | #48518 |
| 03-request-content-log-redaction | logs and error texts show media URLs, data: URLs, base64, schemas and tool values by kind and length only; logged exceptions show their type and stack frames, no message | NEAR |
| 04-log-redaction-more-sites | applies 03 to the grammar, tool-call parser, chat serving and diffusion download log lines; host names in fetch errors show as `<host>` | NEAR |
| 05-sampling-param-bounds | 400 on out-of-range `n`, `logit_bias`, `temperature` and `top_logprobs`; out-of-vocab `stop_token_ids` are dropped | #44047 |
| 06-top-logprobs-vocab-bound | 400 on `top_logprobs` / `logprobs` above the vocab size | #49414 |
| 07-logprob-start-len-bound | 400 on `logprob_start_len < -1` on `/generate` | #49758 |
| 08-spec-grammar-reject-prune | prunes a speculative draft branch whose token the grammar rejects | #48117 |
| 09-media-local-paths-opt-in | image, audio and video inputs accept http(s) and data: inputs; `file://` URLs and server paths get a 400, decided without probing the path, unless `SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1` | NEAR |
| 10-session-params-validation | 400 on a `session_params` field of the wrong type; a `replace` turn without `rid` clears the session | #41535, extended |
| 11-expert-distribution-needs-recorder | the `*_expert_distribution_record` routes answer 400 when no recorder is configured | #49358 |
| 12-send-weights-group-validation | the weight-send calls return an error for an unknown or empty group name or a wrong port count | #42093, extended |
| 13-caller-mm-hashes-opt-in | the server computes the multimodal cache identity; caller `mm_hashes` and the `hash` / `pad_value` of preprocessed items are used only with `SGLANG_TRUST_CALLER_MM_HASHES=1` | NEAR |
| 14-transcription-upload-cap | `/v1/audio/transcriptions` reads uploads in chunks and answers 413 above `--audio-transcription-max-file-size-mb` (default 25, 0 turns the cap off) | #43915 |
| 15-diffusion-media-public-urls-only | sglang-diffusion fetches client image and video URLs only over http(s) from public addresses: every resolved address is checked, connections go only to checked addresses (the next one when one is unreachable), each redirect is checked, one timeout covers resolution, connection attempts and response headers, and proxy settings are not read; the loaders read files the server saved itself (the input save dir, `sglang_*` temp dirs) and other local paths only with `SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1`; `SGLANG_DIFFUSION_ALLOW_PRIVATE_MEDIA_URLS=1` drops the address check | NEAR |
| 16-diffusion-operator-only-request-fields | sglang-diffusion answers 400 to `perf_dump_path`, `profile`, `profile_all_stages`, `upscaling_model_path` and `frame_interpolation_model_path` in requests unless `SGLANG_DIFFUSION_ALLOW_REQUEST_DEBUG_FIELDS=1` | NEAR |
| 17-token-id-vocab-bound | 400 on caller token ids outside `[0, vocab_size)`, ids beyond 64 bits included, on every route that takes token ids (`/generate`, `/encode`, `/v1/completions`, `/v1/embeddings`, `/v1/classify`, `/v1/score`) | NEAR |
| 18-embedding-request-order | Generation models reject embedding requests before conversion or tokenization. Multimodal limits count only non-`None` list entries. | NEAR |
| 19-redact-object-repr-addresses | Free text and image, audio and video decode errors replace Python object representations containing memory addresses with `<object>`. | NEAR |
| 20-video-input-opt-in | The shared video helpers (`get_video_bytes`, `load_video`, `encode_video`, `VideoDecoderWrapper`, and `BaseMultimodalProcessor.get_estimated_frames_list`) require `SGLANG_ALLOW_VIDEO_INPUTS=1`. `encode_video` and `get_estimated_frames_list` also check `SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1` before file-existence or decoder calls. | NEAR |
| 21-video-and-container-opt-in | `_normalize_video_input`, `decode_audio_container`, `extract_audio_from_video_bytes`, `TokenizerManager._validate_mm_limits` (for requests carrying non-`None` `video_data`), the `moss_vl`, `dots_note_omni` and `sglang.utils` video helpers, and `sglang.multimodal_gen.runtime.utils.vision` (`load_video`, `_read_video_frames`) require `SGLANG_ALLOW_VIDEO_INPUTS=1`. `input_validation` checks the `.mp4` suffix case-insensitively, and `multimodal_gen.runtime.entrypoints.utils` imports `imageio_ffmpeg` lazily inside `_resolve_ffmpeg_exe`. | NEAR |
| 22-transcription-endpoint-gating | `POST /v1/audio/transcriptions` and `WS /v1/realtime` require a registered transcription adapter for the loaded architecture and a positive (or unset) `audio` entry in `--limit-mm-data-per-request`; unsupported models and `audio: 0` limits return 400 (or `not_supported` over WebSocket) before reading uploads or probing audio duration. | NEAR |
| 23-upload-names-by-request-id | sglang-diffusion stores uploaded media as `<request id>_<index>` with a known media extension (image formats, `.mp4`, `.mov`, `.webm`); no other part of the uploaded name is kept. A `data:image/<subtype>` input keeps `<subtype>` as its extension only when it is a known image extension, else `jpg`. The request summary shows `system_prompt` by the display rule of `prompt` and input images by count (`num_input_images`). | NEAR |

Defaults this image sets, which differ from stock v0.5.23: 05-07 and 10-12 reject the out-of-range
values above; 09 and 15 refuse local media paths; 13 ignores caller cache hashes; 14 caps
transcription uploads at 25 MB; 15 fetches diffusion media URLs from public addresses only; 16
refuses the operator-only request fields; 17 rejects token ids outside the vocabulary; 18 rejects
embedding requests on generation models before multimodal preprocessing; 20 and 21 disable video
and media-container helpers by default; 22 rejects transcription requests on models without a
registered transcription adapter or with `audio: 0`; 23 names stored diffusion uploads by request
id and shows `system_prompt` by length and input images by count.

## Packages

`requirements.txt` pins nltk 3.10.4 and defusedxml 0.7.1 by hash.
The build uninstalls the optional Python video packages `av`, `imageio-ffmpeg`, `moviepy` and
`opencv-python-headless`, pins `linux-libc-dev` to 6.8.0-155.155 and purges the nine system
FFmpeg 6 packages. It checks that those four modules, `ffmpeg`/`ffprobe` binaries, and
`libav*`/`libsw*` shared libraries are absent under `/usr`, `/opt` and `/sgl-workspace`, and that
`torchcodec` imports with no FFmpeg backend (`torchcodec.ffmpeg_major_version is None`).
The image omits the Nsight EFA sampler binaries, Cargo registry cache and radix-tree
crate build files. It builds no Rust code.

## Tests

The image includes `test-cpu.sh` and `tests/` under `/usr/share/nearai/sglang-v0.5.23-secure-r6/`.
The script runs six CPU checks.

1. Credential redaction in `tests/test_credential_redaction.py`.
2. Request-content and object representation redaction in `tests/test_request_content_log_redaction.py`.
3. Upstream unit tests for patches 01, 02 and 04.
4. Request validation in `tests/test_request_validation.py` and upstream unit tests, including
   checks for embedding order, padded media lists, image decode errors and video inputs disabled by default.
5. SGLang Diffusion media URLs, request fields and upload names in
   `tests/test_diffusion_media_and_request_fields.py` and the related upstream unit tests.
6. Upstream mem_cache, managers, entrypoints, constrained, multimodal and function_call suites.
   This step sets `SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1` and `SGLANG_ALLOW_VIDEO_INPUTS=1` for
   local files and mocked video decoding. Some tests fetch Hugging Face configs over the network.
   Any failure outside `tests/stock-v0523-known-failures.txt` fails the script.
