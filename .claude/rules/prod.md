---
paths:
  - "prod/*.yaml"
  - "ci/templates/*.yaml"
---

# prod/ compose files

Names, labels and lifecycle of deployables. The hard rules in AGENTS.md apply on top of this file.

## Names
CI derives the name from the rendered file (`ci/checks/names.py`); paths in `ci/data/legacy.txt` are exempt.
- New compose file: copy a file in `ci/templates/`; keep its line-1 header form, key and service order.
- One served model on one engine kind: `prod/<served>-<engine>-<topology>[-<tier>].yaml`.
  - `served` = the repo part of the served name, lowercased (`z-ai/glm-5.3-flash` -> `glm-5.3-flash`).
  - `engine` = `sglang` | `vllm`.
  - `topology` = one token per engine group, `tp<N>` | `dep<N>` | `dp<N>` | `pd<N>`, `x<R>` for R replicas,
    joined by `_` in ascending size (`tp2x4_tp4x2`). `tp4` one TP4 engine; `tp2x4` four TP2 engines;
    `dep8` one engine over 8 data-parallel ranks with expert parallelism; `pd2` one prefill/decode pair, `pd2x2` two
    pairs (KV connector producer and consumer engines), each side spanning 2 GPUs.
  - `tier` only when two files would otherwise share a name; then every such file has a distinct one.
- Several served models or engine kinds: `prod/pack-<purpose>.yaml`. No engine: `prod/util-<verb>-<object>.yaml`.
- Every `deployment` label and `deployment:` log tag equals the file stem.
- Serving and pack files set no top-level `name:`; utility files set `name:` to the file stem.
- Service keys: `model-sg-*`, `model-vllm-*`, `proxy-*`, `model-proxy-registrar*`, `model-downloader*`,
  `nginx*`, `dcgm-*`, `sidecar-*`, `otelcol-contrib`.
- Engine labels: `served_model`, `model_path`, `deployment` (= file stem), `engine_image`, `instance`,
  `config_variant`; change `config_variant` when image, command or env changes, other than by a comment edit.
- Model pin: the engine loads `models--<org>--<repo>/snapshots/<40hex>` offline; the downloader
  fetches the same repo at the same `--revision`. Env names `UPPER_SNAKE`.
- Comment wording follows [docs.md](docs.md).

## Instances and registrars
An instance is one engine set and everything only for it: router, proxy, registrar and its own published ports.
A deployment stops the registrar to take the instance out of rotation, updates the rest and starts the registrar
again. Each instance has its own registrar, also when a file serves several models. `ci/checks/registrar.py` requires:
- `registrar.stop`: `stop_grace_period` of 90 s or more; a TERM trap and an unregister; no foreground sleep over 10 s
  before the stop. The script unregisters again after 35 s, one sync interval of the proxies later.
- `registrar.health`: the health check reads `/tmp/registrar_registered`, which the script sets to the time of each
  successful registration and to 0 when it unregisters. The first registration follows a 2xx answer to a real request.
- `registrar.busy`: 503, a dropped connection or a timeout counts as busy only when `/healthz` is good.
- `registrar.instance`: a proxy has one backend, an engine or its router, and a registrar one instance.
- `registrar.script`: the script is exactly `ci/data/registrar.sh`, with `$` written as `$$`. What differs between
  registrars goes in `ROUTES`, one `port tls_port model domain` line per route of the instance.
- `registrar.hash`: the label `config-hash` is the hash of the script; the check prints it. Compose does not restart a
  service when only the content of its config changes.

New files follow the rules. `registrar_pending_files` and `registrar_own_script_files` (every rule but
`registrar.script`) in `ci/data/services.allow.json` only shrink.

## Port-block stacks
A stack whose external ports are a block starting at `HOST_PORT_BASE` (HTTP at +0, TLS at +44, or the explicit
`HOST_HTTP_PORT` and `HOST_TLS_PORT`) is listed under `port_block_files` in `ci/data/services.allow.json`:
`{"file": "prod/<name>.yaml", "gpus": <N>}`, with `gpus` the number of GPUs the stack's machine has (1 to 8).
Optional `shared_gpu_ids` names GPU ids that several engines share; `"registrar": false` declares a stack that
registers no endpoint. A file that mentions `HOST_PORT_BASE` and is
not listed fails `portblock.declared`. For a listed file `ci/checks/portblock.py` requires:
- `portblock.gpu-ids`: every id in `device_ids`, `NVIDIA_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` is a literal
  below `gpus` (`CUDA_VISIBLE_DEVICES` counts the GPUs the service can see); `count` is at most `gpus`; engines
  and any other service that reserves a GPU (a dcgm exporter excepted) together use every GPU; dcgm exporters
  together monitor every GPU.
- `portblock.gpu-engines`: every engine reserves a GPU; no GPU is claimed by two such services unless listed in
  `shared_gpu_ids`; they do not claim more GPUs than `gpus`.
- `portblock.registrar`: a registrar that registers an endpoint reads `HOST_PORT_BASE`, passes the port variables
  through from deploy time, has no literal external or routing port (an advertised port is `HOST_PORT_BASE` plus
  an offset, which may differ per model), sends `routing_port` in every `register/endpoint` call, and probes the
  local proxy, not the advertised address. A stack declared with `"registrar": false` registers no endpoint.
- `portblock.vllm-cc`: every vLLM engine sets `VLLM_CONFIDENTIAL_COMPUTE=1`.

## Lifecycle
- Status is `live`, `candidate` or `standby`, only in the README table, never in a compose file.
- `live` runs in production. A `candidate` is being rolled out now. It has the same service keys as
  the live file it replaces (same served-name set), or an announced change with an exception entry.
- `standby` is kept and not deployed (a fallback or a later rollout step). It is outside the one-candidate-per-
  serving-group and key-set rules; promote it to `candidate` when it is rolled out.
- Everything else not in production is deleted. Rollback = redeploy an older tag.
- Never rename a deployed file in place: its labels and project name would change. A functional change
  (the rendered config differs) to a legacy file ships as a new standard-named candidate, except a fix
  that closes a waiver or known gap in docs/verifying.md, moves a literal to a deploy-time variable, only
  drops log records or removes or redacts log fields, or rewrites a script without changing what it does
  (shown in the PR). Comment- or doc-only edits stay.
- Moving a deployed file takes two PRs: add the new file as candidate; the promotion PR deletes the
  old file, its table row, its legacy line and its doc.
- Before deleting a file a host may run, check the deployment manager and say so in the PR.
