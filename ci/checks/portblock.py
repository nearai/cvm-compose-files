"""portblock: GPU ids, engines, registrars and vLLM settings of a stack whose machine has a given GPU count.

A stack whose external ports are a block starting at HOST_PORT_BASE is declared in `ci/data/services.allow.json`
under `port_block_files`: `{"file": "prod/<name>.yaml", "gpus": <N>}`, plus an optional `shared_gpu_ids` list of
GPU ids that several engines may share and an optional `"registrar": false` for a stack that registers no endpoint.
`gpus` is the number of GPUs the stack's machine has. The rules below apply to declared files only; a file that reads HOST_PORT_BASE and is not declared fails `portblock.declared`.

The checks read the render with `interpolate=False` (see stack.py).
"""

import json
import re

from common import Finding, engine_kind, engines
from stack import DCGM_IMAGE, as_list, config_sources, config_text, env_of, image_of

RULES = [
    "portblock.declared", "portblock.gpu-ids", "portblock.gpu-engines", "portblock.registrar", "portblock.vllm-cc",
]
DIFF_RULES = []

KEY = "port_block_files"
BLOCK_VAR = "HOST_PORT_BASE"
PORT_VARS = ("HOST_PORT_BASE", "HOST_HTTP_PORT", "HOST_TLS_PORT")
MAX_GPUS = 8
ENDPOINT_CALL = re.compile(r"(?<!un)register/endpoint")
ANY_CALL = re.compile(r"register/(endpoint|model)")
# `$${HOST_IP}:8000`: an advertised address with a literal port.
LITERAL_ENDPOINT = re.compile(r"\$+\{?HOST_IP\}?:\d")
LITERAL_ROUTING_PORT = re.compile(r"routing_port\\?\"\s*:\s*\d")
LITERAL_PORT_VAR = re.compile(
    r"(?m)^\s*(HTTP_PORT|TLS_PORT|HOST_HTTP_PORT|HOST_TLS_PORT)=[\"']?(\d|\$+\{\w+:-\d)")
# `$${HOST_IP}:` followed by an arithmetic expansion or a variable: the advertised port.
ADVERTISED = re.compile(r"\$+\{?HOST_IP\}?:(?:\$+\(\((?P<expr>.*?)\)\)|\$+\{?(?P<name>\w+)\}?)")
HOST_IP_PROBE = re.compile(r"https?://\$+\{?HOST_IP")


def _s(v):
    return "" if v is None else str(v)


# ---------------------------------------------------------------- declaration

def declarations(ctx):
    """({file: entry}, findings) from `port_block_files`."""
    out, found = {}, []
    entries = ctx.services_allow.get(KEY, [])
    if not isinstance(entries, list):
        return {}, [Finding("ci/data/services.allow.json", 0, "portblock.declared", f"{KEY} must be a list", key=KEY)]
    for i, e in enumerate(entries):
        where = f"{KEY} entry {i + 1}"
        f = e.get("file") if isinstance(e, dict) else None
        n = e.get("gpus") if isinstance(e, dict) else None
        shared = e.get("shared_gpu_ids", []) if isinstance(e, dict) else None
        bad = None
        if not isinstance(e, dict) or set(e) - {"file", "gpus", "shared_gpu_ids", "registrar"}:
            bad = "needs file, gpus and optionally shared_gpu_ids and registrar"
        elif "registrar" in e and e["registrar"] is not False:
            bad = "registrar must be false when set"
        elif not isinstance(f, str) or f in out:
            bad = "file must be a path listed once"
        elif not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_GPUS:
            bad = f"gpus must be a whole number from 1 to {MAX_GPUS}"
        elif not isinstance(shared, list) or any(
                not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < n for x in shared):
            bad = "shared_gpu_ids must be GPU ids below gpus"
        if bad:
            found.append(Finding("ci/data/services.allow.json", 0, "portblock.declared", f"{where}: {bad}",
                                 key=f"{where}:{bad}"))
        else:
            out[f] = e
    return out, found


def uses_block(model):
    return BLOCK_VAR in json.dumps(model)


# ---------------------------------------------------------------- GPU ids

def literal_id(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v >= 0 else None
    return int(v) if isinstance(v, str) and v.isdigit() else None


def device_entries(svc):
    res = (svc.get("deploy") or {}).get("resources") or {}
    return [d for d in as_list((res.get("reservations") or {}).get("devices")) if isinstance(d, dict)]


def gpu_claims(svc, gpus):
    """What one service asks for: (ids, anon, reserved, errors).

    `ids` are physical GPU ids, `anon` is the number of GPUs asked for by count alone, `all` counts as every id.
    """
    ids, anon, reserved, errs = set(), 0, False, []
    for d in device_entries(svc):
        reserved = True
        if "device_ids" in d:
            for raw in as_list(d["device_ids"]):
                n = literal_id(raw)
                if n is None:
                    errs.append("device_ids holds a value that is not a literal GPU number")
                else:
                    ids.add(n)
            continue
        count = d.get("count")
        if count is None or count == "all" or count == -1:
            ids |= set(range(gpus))
            continue
        n = literal_id(count)
        if n is None:
            errs.append("count is not a literal number or all")
        else:
            anon += n
            if n > gpus:
                errs.append(f"count {n} exceeds the {gpus} GPUs of the machine")
    env = env_of(svc)
    visible = env.get("NVIDIA_VISIBLE_DEVICES")
    if visible is not None:
        word = visible.strip()
        if word == "all":
            if not reserved:
                ids |= set(range(gpus))
                reserved = True
        elif word and word not in ("void", "none"):
            for tok in word.split(","):
                n = literal_id(tok.strip())
                if n is None:
                    errs.append("NVIDIA_VISIBLE_DEVICES holds a value that is not a literal GPU number")
                else:
                    ids.add(n)
                    reserved = True
    for i in sorted(ids):
        if i >= gpus:
            errs.append(f"GPU id {i} is not below the declared GPU count {gpus}")
    cuda = env.get("CUDA_VISIBLE_DEVICES")
    if cuda is not None and cuda.strip():
        seen = len(ids) + anon if (ids or anon) else gpus
        for tok in cuda.split(","):
            n = literal_id(tok.strip())
            if n is None:
                errs.append("CUDA_VISIBLE_DEVICES holds a value that is not a literal GPU number")
            elif n >= seen:
                errs.append(f"CUDA_VISIBLE_DEVICES id {n} is not below the {seen} GPUs the service can see")
    return ids, anon, reserved, errs


def covered(claims, gpus):
    """GPU ids not covered by `claims` ((ids, anon) pairs); with anonymous counts only the total is known."""
    ids = set().union(*[c[0] for c in claims]) if claims else set()
    anon = sum(c[1] for c in claims)
    if anon:
        return [] if len(ids) + anon >= gpus else ["total"]
    return sorted(set(range(gpus)) - ids)


def gpu_users(services, engine_keys):
    """Engines plus every other service that reserves devices, except dcgm exporters."""
    others = {n for n, s in services.items() if device_entries(s) and not DCGM_IMAGE.match(image_of(s))}
    return sorted(set(engine_keys) | others)


def check_gpus(path, services, engine_keys, gpus, shared, out):
    claims = {name: gpu_claims(svc, gpus) for name, svc in services.items()}
    for name, (_, _, _, errs) in claims.items():
        for msg in dict.fromkeys(errs):
            out.append(Finding(path, 0, "portblock.gpu-ids", f"{path}: services.{name}: {msg}", key=f"{name}:{msg}"))
    eng = {n: claims[n] for n in gpu_users(services, engine_keys)}
    missing = covered([(c[0], c[1]) for c in eng.values()], gpus)
    if missing:
        what = "GPUs are" if missing == ["total"] else "GPU ids " + ", ".join(map(str, missing)) + " are"
        out.append(Finding(path, 0, "portblock.gpu-ids",
                           f"{path}: {what} not used by any engine or other GPU service (the file declares {gpus} GPUs)",
                           key="engines-cover"))
    dcgm = {n: claims[n] for n, s in services.items() if DCGM_IMAGE.match(image_of(s))}
    if not dcgm:
        out.append(Finding(path, 0, "portblock.gpu-ids", f"{path}: no dcgm exporter monitors the GPUs",
                           key="no-dcgm"))
    else:
        unmonitored = covered([(c[0], c[1]) for c in dcgm.values()], gpus)
        if unmonitored:
            what = "GPUs are" if unmonitored == ["total"] else "GPU ids " + ", ".join(map(str, unmonitored)) + " are"
            out.append(Finding(path, 0, "portblock.gpu-ids", f"{path}: {what} not monitored by a dcgm exporter",
                               key="dcgm-cover"))
    owners = {}
    anon = 0
    for name, (ids, n, reserved, _) in sorted(eng.items()):
        if not reserved and not n:
            out.append(Finding(path, 0, "portblock.gpu-engines",
                               f"{path}: services.{name}: engine reserves no GPU", key=f"{name}:none"))
        if name not in engine_keys and not ids and not n:
            out.append(Finding(path, 0, "portblock.gpu-engines",
                               f"{path}: services.{name}: reserves devices but no GPU", key=f"{name}:nogpu"))
        anon += n
        for i in ids:
            owners.setdefault(i, []).append(name)
    for i, names in sorted(owners.items()):
        if len(names) > 1 and i not in shared and i < gpus:
            out.append(Finding(path, 0, "portblock.gpu-engines",
                               f"{path}: GPU id {i} is claimed by services {', '.join(names)}; "
                               "list it in shared_gpu_ids if they share it", key=f"gpu{i}"))
    if len(owners) + anon > gpus:
        out.append(Finding(path, 0, "portblock.gpu-engines",
                           f"{path}: services claim {len(owners) + anon} GPUs, the machine has {gpus}", key="total"))


# ---------------------------------------------------------------- registrars and vLLM

def call_text(script, start):
    """The shell command that begins at `start`: its line and every continuation line."""
    lines = script[start:].split("\n")
    out = [lines[0]]
    for line in lines[1:]:
        if not out[-1].rstrip().endswith("\\"):
            break
        out.append(line)
    return "\n".join(out)


def advertised_ports(script):
    """Advertised `${HOST_IP}:<port>` forms in `script` whose port is not derived from a port-block variable."""
    bad = []
    for m in ADVERTISED.finditer(script):
        expr, name = m.group("expr"), m.group("name")
        if expr is not None:
            ok = any(v in expr for v in PORT_VARS)
        else:
            assigned = re.findall(r"(?m)^\s*" + re.escape(name) + r"=(.*)$", script)
            ok = any(any(v in line for v in PORT_VARS) for line in assigned)
        if not ok:
            bad.append(m.group(0))
    return bad


def check_registrars(path, model, services, out, registrar=True):
    endpoint_owner = False
    for name, svc in sorted(services.items()):
        scripts = [t for t in (config_text(model, s) for s in config_sources(svc)) if t and ANY_CALL.search(t)]
        if not scripts:
            continue
        where = f"{path}: services.{name}"
        env = env_of(svc)
        for script in scripts:
            if HOST_IP_PROBE.search(script):
                out.append(Finding(path, 0, "portblock.registrar",
                                   f"{where}: health checks must go to the local proxy, not to the advertised "
                                   "host address", key=f"{name}:probe"))
            if LITERAL_ENDPOINT.search(script) or LITERAL_PORT_VAR.search(script):
                out.append(Finding(path, 0, "portblock.registrar",
                                   f"{where}: the external port is a literal; derive it from {BLOCK_VAR} or from "
                                   "HOST_HTTP_PORT and HOST_TLS_PORT", key=f"{name}:literal"))
            if advertised_ports(script):
                out.append(Finding(path, 0, "portblock.registrar",
                                   f"{where}: an advertised port is not derived from {BLOCK_VAR} (an offset "
                                   "from it per model is allowed) or from HOST_HTTP_PORT and HOST_TLS_PORT",
                                   key=f"{name}:advertised"))
            if LITERAL_ROUTING_PORT.search(script):
                out.append(Finding(path, 0, "portblock.registrar",
                                   f"{where}: routing_port is a literal; derive it from {BLOCK_VAR} or "
                                   "HOST_TLS_PORT", key=f"{name}:routing-literal"))
            for i, m in enumerate(ENDPOINT_CALL.finditer(script), 1):
                if "routing_port" not in call_text(script, m.start()):
                    out.append(Finding(path, 0, "portblock.registrar",
                                       f"{where}: register/endpoint call {i} does not send routing_port",
                                       key=f"{name}:routing-{i}"))
        if not any(ENDPOINT_CALL.search(t) for t in scripts):
            continue
        if not registrar:
            out.append(Finding(path, 0, "portblock.registrar",
                               f"{where}: registers an endpoint, but the file is declared with registrar false",
                               key=f"{name}:unexpected"))
            continue
        endpoint_owner = True
        if not any(BLOCK_VAR in t for t in scripts):
            out.append(Finding(path, 0, "portblock.registrar",
                               f"{where}: the script that registers an endpoint does not read {BLOCK_VAR}",
                               key=f"{name}:script"))
        for var in PORT_VARS:
            value = env.get(var)
            if value is None and var == BLOCK_VAR:
                out.append(Finding(path, 0, "portblock.registrar",
                                   f"{where}.environment: {var} is not passed to the registrar", key=f"{name}:{var}"))
            elif value is not None and not value.startswith("${" + var):
                out.append(Finding(path, 0, "portblock.registrar",
                                   f"{where}.environment: {var} must be passed through from the deploy-time "
                                   f"variable, as ${{{var}:-}}", key=f"{name}:{var}"))
    if registrar and not endpoint_owner:
        out.append(Finding(path, 0, "portblock.registrar",
                           f"{path}: no registrar registers an endpoint from {BLOCK_VAR}", key="none"))


def check_vllm(path, services, engine_keys, out):
    for name in engine_keys:
        svc = services[name]
        if engine_kind(name, svc) != "vllm":
            continue
        if env_of(svc).get("VLLM_CONFIDENTIAL_COMPUTE") != "1":
            out.append(Finding(path, 0, "portblock.vllm-cc",
                               f"{path}: services.{name}.environment: VLLM_CONFIDENTIAL_COMPUTE must be 1",
                               key=name))


# ---------------------------------------------------------------- guard

def check(ctx):
    declared, out = declarations(ctx)
    deployables = ctx.head.deployables()
    for path in sorted(set(declared) - set(deployables)):
        out.append(Finding(path, 0, "portblock.declared", f"{path}: listed in {KEY} but missing", key=path))
    for path in deployables:
        model = ctx.raw(path)
        if model is None:
            continue
        entry = declared.get(path)
        if entry is None:
            if uses_block(model):
                out.append(Finding(path, 0, "portblock.declared",
                                   f"{path}: reads {BLOCK_VAR} but is not listed in {KEY} in "
                                   "ci/data/services.allow.json", key=path))
            continue
        services = model.get("services") or {}
        keys = engines(path, model, ctx.services_allow)
        check_gpus(path, services, keys, entry["gpus"], set(entry.get("shared_gpu_ids", [])), out)
        check_registrars(path, model, services, out, entry.get("registrar", True))
        check_vllm(path, services, keys, out)
    return out


# ---------------------------------------------------------------- self-test fixtures

SGLANG = "nearaidev/sglang@sha256:" + "0" * 64
VLLM = "nearaidev/vllm@sha256:" + "0" * 64
DCGM = "nvcr.io/nvidia/k8s/dcgm-exporter@sha256:" + "0" * 64
CURL = "curlimages/curl@sha256:" + "0" * 64
P = "prod/a.yaml"
SERVICES = "ci/data/services.allow.json"
SCRIPT = r"""#!/bin/sh
HTTP_PORT="$${HOST_HTTP_PORT:-$$((HOST_PORT_BASE + 0))}"
TLS_PORT="$${HOST_TLS_PORT:-$$((HOST_PORT_BASE + 44))}"
ENDPOINT="$${HOST_IP}:$${HTTP_PORT}"
LOCAL_TLS_PORT=8444
curl -sS -X POST "$$PROXY_URL/register/endpoint" \
  -H "Content-Type: application/json" \
  -d "{\"endpoint\":\"$$ENDPOINT\",\"routing_port\":$$TLS_PORT}"
curl -sS -X POST "$$PROXY_URL/unregister/endpoint" -d "{\"endpoint\":\"$$ENDPOINT\"}"
curl -sS "http://$$LOCAL_HTTP/v1/models"
"""


# Several models behind one registrar: each guest port maps to HOST_PORT_BASE plus its offset from 8000.
MULTI = r"""#!/bin/sh
TLS_PORT=$$((HOST_PORT_BASE + 44))
endpoint_of() { echo "$${HOST_IP}:$$((HOST_PORT_BASE + $$1 - 8000))"; }
for port in 8002 8003; do
  EP="$$(endpoint_of "$$port")"
  curl -sS "http://$$LOCAL_HOST:$$port/v1/models"
  curl -sS -X POST "$$PROXY_URL/register/endpoint" \
    -d "{\"endpoint\":\"$$EP\",\"routing_port\":$$TLS_PORT}"
done
"""


def _dev(**kw):
    return {"resources": {"reservations": {"devices": [dict(driver="nvidia", capabilities=["gpu"], **kw)]}}}


def _model(**changes):
    m = {
        "configs": {"registrar_script": {"content": SCRIPT}},
        "services": {
            "model-sg-a": {"image": SGLANG, "deploy": _dev(device_ids=["0"])},
            "model-vllm-b": {"image": VLLM, "deploy": _dev(device_ids=["1"]),
                             "environment": ["VLLM_CONFIDENTIAL_COMPUTE=1", "CUDA_VISIBLE_DEVICES=0"]},
            "dcgm": {"image": DCGM, "deploy": _dev(count="all")},
            "registrar": {"image": CURL, "configs": [{"source": "registrar_script"}],
                          "environment": ["HOST_PORT_BASE=${HOST_PORT_BASE:-}", "HOST_HTTP_PORT=${HOST_HTTP_PORT:-}",
                                          "HOST_TLS_PORT=${HOST_TLS_PORT:-}"]},
            "proxy": {"image": "nearaidev/vllm-proxy-rs@sha256:" + "0" * 64,
                      "environment": ["NVIDIA_VISIBLE_DEVICES=all"]},
        },
    }
    for path, value in changes.items():
        node = m
        keys = path.split("/")
        for k in keys[:-1]:
            node = node[k]
        if value is None:
            del node[keys[-1]]
        else:
            node[keys[-1]] = value
    return m


def _files(entries=None):
    entry = [{"file": P, "gpus": 2}] if entries is None else entries
    return {P: "services: {}\n", SERVICES: json.dumps({"services": [], "env": [], KEY: entry})}


def _case(name, rule, model, files=None):
    return (name, rule, files or _files(), None, None, None, {"raw": {P: model}})


def _script(old, new):
    assert old in SCRIPT
    return {"content": SCRIPT.replace(old, new)}


EIGHT = {
    "services": {f"model-sg-{i}": {"image": SGLANG, "deploy": _dev(device_ids=[str(i)])} for i in range(8)}
}
BASE = _model()["services"]

CASES = [
    _case("declared two-GPU stack", None, _model()),
    _case("a file outside the registry uses ids 0 to 7", None, EIGHT, _files([])),
    _case("count forms within the declared count", None,
          _model(**{"services/model-sg-a/deploy": _dev(count=1), "services/model-vllm-b/deploy": _dev(count=1)})),
    _case("two engines share a declared GPU", None,
          _model(**{"services/model-vllm-b/deploy": _dev(device_ids=["0"]),
                    "services/model-sg-a/deploy": _dev(device_ids=["0", "1"])}),
          _files([{"file": P, "gpus": 2, "shared_gpu_ids": [0]}])),
    _case("a stack without a registrar, declared so", None,
          _model(**{"services/registrar": None, "configs/registrar_script": None}),
          _files([{"file": P, "gpus": 2, "registrar": False}])),
    _case("a stack that registers a model only", None,
          _model(**{"configs/registrar_script": {"content": "#!/bin/sh\ncurl -X POST \"$$U/register/model\"\n"},
                    "services/registrar/environment": []}),
          _files([{"file": P, "gpus": 2, "registrar": False}])),
    _case("undeclared file reads the block variable", "portblock.declared", _model(), _files([])),
    _case("declared file is missing", "portblock.declared", EIGHT,
          _files([{"file": "prod/missing.yaml", "gpus": 2}])),
    _case("declared GPU count is zero", "portblock.declared", EIGHT, _files([{"file": P, "gpus": 0}])),
    _case("registrar false with a registering script", "portblock.registrar", _model(),
          _files([{"file": P, "gpus": 2, "registrar": False}])),
    _case("registrar true is not a declaration", "portblock.declared", _model(),
          _files([{"file": P, "gpus": 2, "registrar": True}])),
    _case("GPU ids still checked without a registrar", "portblock.gpu-ids",
          _model(**{"services/registrar": None, "configs/registrar_script": None,
                    "services/model-vllm-b/deploy": _dev(device_ids=["2"])}),
          _files([{"file": P, "gpus": 2, "registrar": False}])),
    _case("GPU id at the declared count", "portblock.gpu-ids",
          _model(**{"services/model-vllm-b/deploy": _dev(device_ids=["2"])})),
    _case("GPU id that is not a number", "portblock.gpu-ids",
          _model(**{"services/model-vllm-b/deploy": _dev(device_ids=["${GPU}"])})),
    _case("count above the declared count", "portblock.gpu-ids",
          _model(**{"services/dcgm/deploy": _dev(count=3)})),
    _case("NVIDIA_VISIBLE_DEVICES above the declared count", "portblock.gpu-ids",
          _model(**{"services/dcgm/environment": ["NVIDIA_VISIBLE_DEVICES=0,1,2"]})),
    _case("CUDA_VISIBLE_DEVICES above the visible GPUs", "portblock.gpu-ids",
          _model(**{"services/model-vllm-b/environment": ["VLLM_CONFIDENTIAL_COMPUTE=1",
                                                          "CUDA_VISIBLE_DEVICES=1"]})),
    _case("a GPU no engine uses", "portblock.gpu-ids",
          _model(**{"services/model-vllm-b": None})),
    _case("engines by count cover too few GPUs", "portblock.gpu-ids",
          _model(**{"services/model-sg-a/deploy": _dev(count=1), "services/model-vllm-b/deploy": _dev(count=0)})),
    _case("a GPU no dcgm exporter monitors", "portblock.gpu-ids",
          _model(**{"services/dcgm/deploy": _dev(device_ids=["0"])})),
    _case("no dcgm exporter", "portblock.gpu-ids", _model(**{"services/dcgm": None})),
    _case("a GPU used only by a service that is not an engine", None,
          _model(**{"services/model-vllm-b/deploy": _dev(device_ids=["0"]),
                    "services/tool": {"image": CURL, "deploy": _dev(device_ids=["1"])}}),
          _files([{"file": P, "gpus": 2, "shared_gpu_ids": [0]}])),
    _case("a service that is not an engine shares a GPU", "portblock.gpu-engines",
          _model(**{"services/tool": {"image": CURL, "deploy": _dev(device_ids=["1"])}})),
    _case("two engines claim one GPU", "portblock.gpu-engines",
          _model(**{"services/model-vllm-b/deploy": _dev(device_ids=["0", "1"])})),
    _case("an engine asks for all GPUs next to another", "portblock.gpu-engines",
          _model(**{"services/model-sg-a/deploy": _dev(count="all")})),
    _case("engine counts above the machine", "portblock.gpu-engines",
          _model(**{"services/model-sg-a/deploy": _dev(count=2), "services/model-vllm-b/deploy": _dev(count=1)})),
    _case("an engine without a GPU reservation", "portblock.gpu-engines",
          _model(**{"services/model-sg-c": {"image": SGLANG}})),
    _case("registrar with a literal endpoint port", "portblock.registrar",
          _model(**{"configs/registrar_script": _script('ENDPOINT="$${HOST_IP}:$${HTTP_PORT}"',
                                                        'ENDPOINT="$${HOST_IP}:8000"')})),
    _case("one registrar, an offset from the block variable per model", None,
          _model(**{"configs/registrar_script": {"content": MULTI}})),
    _case("offset from a derived variable per model", None,
          _model(**{"configs/registrar_script": {"content": MULTI.replace(
              'EP="$$(endpoint_of "$$port")"', 'OFFSET=$$((HOST_PORT_BASE + 2))\n  EP="$${HOST_IP}:$${OFFSET}"')}})),
    _case("per-model advertised port from a literal loop value", "portblock.registrar",
          _model(**{"configs/registrar_script": {"content": MULTI.replace(
              'EP="$$(endpoint_of "$$port")"', 'EP="$${HOST_IP}:$$port"')}})),
    _case("per-model advertised port from an argument", "portblock.registrar",
          _model(**{"configs/registrar_script": {"content": MULTI.replace(
              'echo "$${HOST_IP}:$$((HOST_PORT_BASE + $$1 - 8000))"', 'echo "$${HOST_IP}:$$1"')}})),
    _case("registrar with a literal default port", "portblock.registrar",
          _model(**{"configs/registrar_script": _script('TLS_PORT="$${HOST_TLS_PORT:-$$((HOST_PORT_BASE + 44))}"',
                                                        'TLS_PORT="$${TLS_PORT_X:-8001}"')})),
    _case("registrar with a literal port variable", "portblock.registrar",
          _model(**{"configs/registrar_script": _script('TLS_PORT="$${HOST_TLS_PORT:-$$((HOST_PORT_BASE + 44))}"',
                                                        "TLS_PORT=8444")})),
    _case("registrar with a literal routing port", "portblock.registrar",
          _model(**{"configs/registrar_script": _script("\\\"routing_port\\\":$$TLS_PORT",
                                                        "\\\"routing_port\\\":8444")})),
    _case("registration without routing_port", "portblock.registrar",
          _model(**{"configs/registrar_script": _script(',\\"routing_port\\":$$TLS_PORT', "")})),
    _case("registrar health check through the host address", "portblock.registrar",
          _model(**{"configs/registrar_script": _script('"http://$$LOCAL_HTTP/v1/models"',
                                                        '"http://$${HOST_IP}:$${HTTP_PORT}/v1/models"')})),
    _case("registrar without the block variable", "portblock.registrar",
          _model(**{"services/registrar/environment": ["HOST_HTTP_PORT=${HOST_HTTP_PORT:-}"]})),
    _case("registrar with a literal block value", "portblock.registrar",
          _model(**{"services/registrar/environment": ["HOST_PORT_BASE=11700"]})),
    _case("no registrar registers an endpoint", "portblock.registrar",
          _model(**{"services/registrar": None})),
    _case("vLLM engine without the confidential-compute setting", "portblock.vllm-cc",
          _model(**{"services/model-vllm-b/environment": ["CUDA_VISIBLE_DEVICES=0"]})),
    _case("vLLM engine with the setting from a variable", "portblock.vllm-cc",
          _model(**{"services/model-vllm-b/environment": ["VLLM_CONFIDENTIAL_COMPUTE=${CC:-1}"]})),
]
