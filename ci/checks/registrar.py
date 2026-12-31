"""registrar: what a deployment relies on to take one serving instance out of rotation and put it back.

An instance is one engine set and everything only for it: router, proxy and registrar. The rules apply to every
service whose script calls register/endpoint, and to every inference proxy of a file that has one. Files under
`registrar_pending_files` in `ci/data/services.allow.json` are exempt until they follow the rules. The script itself is
`ci/data/registrar.sh`; files under `registrar_own_script_files` follow every rule with a script of their own.

The checks read the render with `interpolate=False` (see stack.py).
"""

import hashlib
import json
import re

from common import Finding, SERVICES
from stack import as_list, config_sources, config_text, env_of

RULES = ["registrar.stop", "registrar.health", "registrar.busy", "registrar.instance", "registrar.hash",
         "registrar.script", "registrar.pending"]
DIFF_RULES = []

PENDING = "registrar_pending_files"
OWN = "registrar_own_script_files"
CANONICAL = "ci/data/registrar.sh"
MARKER = "/tmp/registrar_registered"
HASH_LABEL = "config-hash"
MIN_GRACE_S = 90
MAX_SLEEP_S = 10
ENDPOINT_CALL = re.compile(r"(?<!un)register/endpoint")
TRAP = re.compile(r"(?m)^\s*trap\s.*\b(?:SIG)?TERM\b")
FUNCTION = re.compile(r"(?ms)^([ ]*)\w+\(\) \{\n(.*?)^\1\}")
# One loop over several literal ports: several instances behind one registrar.
PORT_LOOP = re.compile(r"(?m)^\s*for\s+\w+\s+in\s+\d+\s+\d+")
SLEEP = re.compile(r"(?m)^\s*sleep\s+(\S+)\s*(&?)")
# The probe answers that can mean a full queue: HTTP 503, or curl's 52 (no answer) and 56 (connection reset).
BUSY = re.compile(r"(?m)^\s*(?:503|(?:\d+\|)*(?:52|56)(?:\|\d+)*)\)")
HEALTHZ_CALL = re.compile(r"https?://\S+/healthz")
DURATION = re.compile(r"(\d+)(h|m|s)")


def seconds(value):
    """Compose renders a duration as 1h2m3s."""
    text = str(value or "")
    if not re.fullmatch(r"(\d+[hms])+", text):
        return 0
    return sum(int(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in DURATION.findall(text))


def script_hash(script):
    """Twelve hex digits of the SHA-256 of the script as rendered, `$$` included."""
    return hashlib.sha256(script.encode()).hexdigest()[:12]


def check_stop(where, name, svc, script, bad):
    if seconds(svc.get("stop_grace_period")) < MIN_GRACE_S:
        bad("registrar.stop", f"{where}.stop_grace_period must be at least {MIN_GRACE_S}s", f"{name}:grace")
    if not TRAP.search(script) or "unregister/endpoint" not in script:
        bad("registrar.stop", f"{where}: the script must trap TERM and unregister its endpoint", f"{name}:trap")
    # A function that unregisters may wait: it runs after the stop.
    rest = FUNCTION.sub(lambda m: "" if "unregister" in m.group(2) else m.group(0), script)
    for n, background in SLEEP.findall(rest):
        if not background and not (n.isdigit() and int(n) <= MAX_SLEEP_S):
            bad("registrar.stop", f"{where}: a sleep over {MAX_SLEEP_S}s must run in the background and be waited "
                "for, so that a stop interrupts it", f"{name}:sleep")
            break


def check_file(path, model, canonical, out):
    def bad(rule, msg, key):
        out.append(Finding(path, 0, rule, msg, key=key))

    services = model.get("services") or {}
    found = False
    for name, svc in sorted(services.items()):
        script = "\n".join(t for t in (config_text(model, s) for s in config_sources(svc)) if t)
        if not ENDPOINT_CALL.search(script):
            continue
        found = True
        where = f"{path}: services.{name}"
        # The render keeps `$$`, compose's escape for `$`.
        if script != canonical:
            bad("registrar.script", f"{where}: the script must be exactly {CANONICAL}, with `$` written as `$$`",
                f"{name}:script")
        check_stop(where, name, svc, script, bad)
        if MARKER not in " ".join(str(v) for v in as_list((svc.get("healthcheck") or {}).get("test"))):
            bad("registrar.health", f"{where}.healthcheck must read {MARKER}, the time of the last registration",
                f"{name}:health")
        if BUSY.search(script) and not HEALTHZ_CALL.search(script):
            bad("registrar.busy", f"{where}: a busy answer counts as alive only when /healthz is good", f"{name}:busy")
        if PORT_LOOP.search(script):
            bad("registrar.instance", f"{where}: registers several instances; each has its own registrar",
                f"{name}:ports")
        # Compose compares labels and not the content of a config, so without this an edit never restarts the service.
        if (svc.get("labels") or {}).get(HASH_LABEL) != script_hash(script):
            bad("registrar.hash", f"{where}.labels.{HASH_LABEL} must be '{script_hash(script)}', the hash of its script",
                f"{name}:hash")
    for name, svc in sorted(services.items()):
        if found and "," in (env_of(svc).get("VLLM_BACKEND_URLS") or ""):
            bad("registrar.instance", f"{path}: services.{name}.environment.VLLM_BACKEND_URLS must name one "
                "backend; each engine set has its own proxy and registrar", f"{name}:backends")


def check(ctx):
    out = []
    pending = set(ctx.services_allow.get(PENDING, []))
    own = set(ctx.services_allow.get(OWN, []))
    deployables = ctx.head.deployables()
    canonical = ctx.head.text(CANONICAL).replace("$", "$$") if ctx.head.has(CANONICAL) else None
    for key, listed in ((PENDING, pending), (OWN, own)):
        for path in sorted(listed - set(deployables)):
            out.append(Finding(path, 0, "registrar.pending", f"{path}: listed in {key} but missing", key=path))
    for path in deployables:
        model = ctx.raw(path)
        if model is None:
            continue
        found = []
        check_file(path, model, canonical, found)
        if path in own:
            rest = [f for f in found if f.rule != "registrar.script"]
            if len(rest) == len(found):
                out.append(Finding(path, 0, "registrar.pending", f"{path}: has no script of its own; remove it from "
                                   f"{OWN}", key=path))
            found = rest
        if path not in pending:
            out += found
        elif not found:
            out.append(Finding(path, 0, "registrar.pending", f"{path}: follows the rules now; remove it from {PENDING}",
                               key=path))
    return out


# ---------------------------------------------------------------- self-test fixtures

P = "prod/a.yaml"
SCRIPT = """#!/bin/sh
nap() {
  sleep "$$1" &
  wait $$!
}
unregister_endpoint() {
  curl -X POST "$$PROXY_URL/unregister/endpoint"
}
cleanup() {
  unregister_endpoint
  sleep 35
  unregister_endpoint
  exit 0
}
trap cleanup TERM INT
while true; do
  status=$$(curl -w "%{http_code}" "$$URL/v1/chat/completions")
  case "$$status" in
    2*) curl -X POST "$$PROXY_URL/register/endpoint" && date +%s > /tmp/registrar_registered ;;
    503)
      curl -f "http://$$HOST/healthz" || sleep 5
      ;;
  esac
  nap 60
done
"""


def _model(script=SCRIPT, proxy="http://pd-router-a:9200", **registrar):
    svc = {"configs": [{"source": "s"}], "stop_grace_period": "1m30s",
           "healthcheck": {"test": ["CMD-SHELL", f"[ $$(cat {MARKER}) -gt 0 ]"]},
           "labels": {HASH_LABEL: script_hash(script)}}
    svc.update(registrar)
    return {"configs": {"s": {"content": script}},
            "services": {"model-proxy-registrar-a": svc, "proxy-a": {"environment": {"VLLM_BACKEND_URLS": proxy}}}}


def _case(name, rule, model, pending=(), own=(), canonical=None):
    """The canonical file is the model's own script unless `canonical` is given."""
    if canonical is None:
        canonical = model.get("configs", {}).get("s", {}).get("content", SCRIPT)
    files = {P: "services: {}\n", CANONICAL: canonical.replace("$$", "$"),
             SERVICES: json.dumps({"services": [], "env": [], PENDING: list(pending), OWN: list(own)})}
    return (name, rule, files, None, None, None, {"raw": {P: model}})


def _script(old, new):
    assert old in SCRIPT
    return _model(SCRIPT.replace(old, new))


TWO = "http://pd-router-a:9200,http://pd-router-b:9201"
CASES = [
    _case("an instance that can leave and return", None, _model()),
    _case("no registrar in the file", None, {"services": {"proxy-a": {"environment": {"VLLM_BACKEND_URLS": TWO}}}}),
    _case("a probe that knows no busy answer", None, _script("    503)\n      curl -f \"http://$$HOST/healthz\" || sleep 5\n      ;;\n", "")),
    _case("default grace period", "registrar.stop", _model(stop_grace_period=None)),
    _case("short grace period", "registrar.stop", _model(stop_grace_period="30s")),
    _case("no trap", "registrar.stop", _script("trap cleanup TERM INT\n", "")),
    _case("no unregister", "registrar.stop", _script("unregister/endpoint", "register/model")),
    _case("trap ends the loop, then the script unregisters", None,
          _model(SCRIPT.replace("trap cleanup TERM INT", "trap 'stop=1' TERM")
                 .replace("while true; do", 'while [ -z "$$stop" ]; do') + "cleanup\n")),
    _case("trap by the name SIGTERM", None, _script("trap cleanup TERM INT", "trap cleanup SIGTERM")),
    _case("foreground sleep in the loop", "registrar.stop", _script("  nap 60", "  sleep 60")),
    _case("foreground sleep of a variable length", "registrar.stop", _script("  nap 60", "  sleep $$INTERVAL")),
    _case("no health check", "registrar.health", _model(healthcheck=None)),
    _case("health check of another marker", "registrar.health",
          _model(healthcheck={"test": ["CMD-SHELL", "[ -f /tmp/alive ]"]})),
    _case("busy without healthz", "registrar.busy", _script("http://$$HOST/healthz", "http://$$HOST/v1/models")),
    _case("dropped connection without healthz", "registrar.busy",
          _script("    503)\n      curl -f \"http://$$HOST/healthz\"", "    28|52|56)\n      echo 'no /healthz'")),
    _case("one proxy for two engine sets", "registrar.instance", _model(proxy=TWO)),
    _case("one registrar for several ports", "registrar.instance",
          _script("while true; do\n", "for port in 8002 8003; do echo; done\nwhile true; do\n")),
    _case("no hash of the script", "registrar.hash", _model(labels=None)),
    _case("script edited, hash not", "registrar.hash", _model(SCRIPT + "# edited\n", labels={HASH_LABEL: script_hash(SCRIPT)})),
    _case("a script that is not the canonical one", "registrar.script", _model(), canonical=SCRIPT + "# edited\n"),
    _case("a listed script of its own", None, _model(), own=[P], canonical=SCRIPT + "# edited\n"),
    _case("listed for its own script, has the canonical one", "registrar.pending", _model(), own=[P]),
    _case("pending file", None, _model(proxy=TWO), [P]),
    _case("pending file that follows the rules", "registrar.pending", _model(), [P]),
    _case("pending file that is gone", "registrar.pending", _model(), ["prod/gone.yaml"]),
]
