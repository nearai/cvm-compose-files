# vLLM v0.35.0 with bounded request handling

Stock `vllm/vllm-openai` v0.35.0, pinned by digest, with bounds and validation on request handling,
opt-in caller multimodal UUIDs, one Whisper language fallback, and pinned OpenSSL, glibc and
linux-libc-dev versions. Upstream numbers are vllm-project/vllm pull requests and name where a patch
comes from.

Upstream v0.35.0 includes stop/bad-words bounds (#54721), pooling prompt-count validation (#53473),
and `content:` / `uuid:` domain tagging for multimodal hashes (#66473). This build keeps the
remaining series carried forward from `docker/vllm-v0.33.0-request-bounds-r1` plus the linear-time
error sanitizer, the `stop_token_ids_set` refresh in `update_from_generation_config`, the 2048
`VLLM_MAX_COMPLETION_PROMPTS` default, and opt-in caller multimodal UUIDs.

| patch | what it does | upstream |
|---|---|---|
| 01-error-sanitizer-linear-time | the error-message path sanitizer runs in time linear in the message length | #60233, tests from #52120 |
| 02-cached-tokens-from-engine-only | `kv_transfer_params.remote_prefill_cached_tokens` from a client is rejected (400) and left out of usage, unless `VLLM_TRUST_REMOTE_PREFILL_CACHED_TOKENS=1` | #64918 |
| 03-stop-token-ids-set-refresh | `SamplingParams.update_from_generation_config` refreshes `_stop_token_ids_set` when appending EOS token IDs | NEAR |
| 04-detok-bounded-holdback | flushes incremental detokenization after 16 tokens that never complete a UTF-8 character, keeping a trailing incomplete character so that streamed text matches a one-shot decode; a token id the decode stream rejects is skipped with a warning that carries the error type only | #63668, extended |
| 05-pooling-prompt-count-default | raises the default `VLLM_MAX_COMPLETION_PROMPTS` limit on `/v1/embeddings`, `/pooling`, `/score`, `/rerank`, and `/v1/completions` from 1024 to 2048 | NEAR (on #53473) |
| 06-vision-rope-cache-byte-bound | bounds the Qwen3-VL / Qwen2.5-VL rotary-position cache by bytes | #60607 |
| 07-media-reference-script-reject | accepts uploaded audio/video only when it is media, not an FFmpeg concat, HLS, SDP or XML script | #63701 |
| 08-engine-add-rollback | rolls back request state when the engine add fails; bounds `top_k` and `stream_interval` | #56212 |
| 09-audio-channel-cap | accepts audio up to `VLLM_MAX_AUDIO_CHANNELS` (8) channels, including on the torchcodec backend | #51894, extended |
| 10-mm-uuid-length-cap | caps multimodal `uuid` values and token-in-token-out `mm_hashes` at 128 characters | #57221, extended |
| 11-media-fetch-public-ips-only | engine-side media fetches resolve to public unicast IPs only (`VLLM_MEDIA_URL_ALLOW_PRIVATE_IPS`, 0; loopback, private, link-local, multicast, NAT64 and reserved addresses are refused), connect only to the validated addresses, in answer order, and re-check them after a redirect; one fetch deadline covers name lookup, every connect attempt and every redirect hop; the async path resolves off the event loop; both clients ignore proxy environment variables; the per-host pool cache holds at most 64 pools and is closed with the session | #57825, extended |
| 12-media-client-no-cookies | shared media HTTP clients keep no cookies: a `Set-Cookie` response header is not stored or sent back | #56588 |
| 13-whisper-langdetect-fallback | a detected language vLLM does not list falls back to "en" instead of HTTP 500 | NEAR |
| 14-media-retry-log-fields | media fetch retry warnings carry the attempt count and error type | NEAR |
| 15-mm-caller-uuid-opt-in | multimodal cache keys are computed from media content with `content:` tags; caller `uuid` values are ignored by default and require `VLLM_TRUST_CALLER_MM_UUID=1` (where caller UUID keys carry `uuid:` tags) | NEAR (on #66473) |

Defaults this image sets, which differ from stock v0.35.0:
- 02 takes cached-token counts from the engine.
- 05 caps prompt lists at 2048 (upstream 1024).
- 11 resolves engine-side media fetches to public unicast IPs only and ignores
  `HTTP_PROXY`/`HTTPS_PROXY`.
- 12 keeps no cookies.
- 13 answers "en" for a detected language vLLM does not list.
- 15 computes multimodal cache keys from content with `content:` tags and ignores caller `uuid`
  values unless `VLLM_TRUST_CALLER_MM_UUID=1` is set.

Video decoding is changed by 07 only.

OS: openssl/libssl3t64 3.0.13-0ubuntu3.18, libc6/libc-bin/libc6-dev/libc-dev-bin 2.39-0ubuntu8.13
and linux-libc-dev 6.8.0-155.155, pinned by exact version; the `nearai.os.packages` label lists all
of them. The engine's media fetches load OpenSSL and glibc (TLS, DNS).

## Tests
The image build runs `tests/test_mm_hash_domain.py` against the patched tree.
`test-cpu.sh` (CPU only, installed in the image) checks the patched files against
`PATCHED-FILES.sha256`, runs `tests/test_mm_hash_domain.py`, and runs `tests/test_request_bounds.py`
covering all 15 patches and the upstream-retained bounds.
