"""serving: what each prod engine serves, against the limits of the model it loads.

Model limits live in ci/data/models.json, keyed `<repo>@<40-hex revision>`, taken from the model's
config.json at that revision (`run.py --write-models` adds missing entries). An engine whose pinned
model has no entry fails. The other rules are warnings: CI prints them as annotations and passes,
so they advise and never gate. A deliberate cut is waived in ci/data/exceptions.json with its reason.
Layouts whose proxies send to a router are not covered by serving.inflight.
"""

import json
import re

from common import (
    SHA40, Finding, engine_kind, engines, find_line, flag_values, load_json, model_ref, service_tokens,
)
from pins import HF_ID, SNAPSHOT

MODELS = "ci/data/models.json"
RULES = ["serving.model-data", "serving.context", "serving.image", "serving.inflight"]
WARN_RULES = ["serving.context", "serving.image", "serving.inflight"]
DIFF_RULES = []

CONTEXT_FLAGS = {"vllm": "--max-model-len", "sglang": "--context-length"}
MM_FLAGS = {"vllm": "--limit-mm-per-prompt", "sglang": "--limit-mm-data-per-request"}
IMAGE_OFF = re.compile(r"""["']?image["']?\s*[:=]\s*0(?![\d.])""")
IMAGE_KEYS = ("vision_config", "image_token_id", "image_token_index", "media_placeholder_token_id")
BACKEND_HOST = re.compile(r"(?:\w+://)?([^:/,\s]+)")


def limits_from_config(cfg):
    """{"context", "image"} of one Hugging Face config.json."""
    sub = cfg.get("text_config") or cfg.get("language_config") or {}
    ctx = cfg.get("max_position_embeddings", sub.get("max_position_embeddings"))
    return {"context": ctx if isinstance(ctx, int) else None, "image": any(k in cfg for k in IMAGE_KEYS)}


def model_pin(kind, toks):
    """`<repo>@<revision>` of the model an engine loads, or None."""
    model = model_ref(kind, toks) or ""
    m = SNAPSHOT.search(model)
    if m:
        return f"{m.group(1)}/{m.group(2)}@{m.group(3)}"
    revs = flag_values(toks, "--revision")
    if HF_ID.match(model) and revs and SHA40.match(revs[0]):
        return f"{model}@{revs[0]}"
    return None


def tokens_of(value):
    """An int from 262144, 256k or 0.25m (x1000) or 256K or 0.25M (x1024); None otherwise."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([kKmMgG]?)", value or "")
    if not m:
        return None
    mult = {"": 1, "k": 1000, "K": 1024, "m": 1000 ** 2, "M": 1024 ** 2, "g": 1000 ** 3, "G": 1024 ** 3}[m.group(2)]
    return int(float(m.group(1)) * mult)


def norm_flags(toks):
    """Option names with `_` written as `-`, as the engines' argument parsers accept both."""
    out = []
    for t in toks:
        if t.startswith("--"):
            name, eq, value = t.partition("=")
            t = name.replace("_", "-") + eq + value
        out.append(t)
    return out


def last_value(toks, flag):
    """The value of the last `flag v` or `flag=v`: the one the engine uses."""
    vals = flag_values(toks, flag)
    return vals[-1] if vals else ""


def _option_text(rest):
    """Words up to the next option: a JSON value split on spaces comes back whole."""
    end = next((i for i, t in enumerate(rest) if t.startswith("--")), len(rest))
    return " ".join(rest[:end])


def image_off(toks, flag):
    """True when the last image setting of a multimodal-limit option is 0, in any of its forms:
    `flag {"image": 0}`, `flag={"image": 0}`, `flag.image 0` or `flag.image=0`."""
    state = False
    for i, t in enumerate(toks):
        name, eq, value = t.partition("=")
        if name == flag:
            text = _option_text(([value] if eq else []) + toks[i + 1:])
            if re.search(r"""["']?image["']?\s*[:=]""", text):
                state = bool(IMAGE_OFF.search(text))
        elif name == flag + ".image":
            v = value if eq else (toks[i + 1] if i + 1 < len(toks) else "")
            state = v.strip() == "0"
    return state


def env_of(svc):
    env = svc.get("environment") or {}
    if isinstance(env, list):
        env = dict(e.split("=", 1) for e in env if isinstance(e, str) and "=" in e)
    return {k: "" if v is None else str(v) for k, v in env.items()}


def backend_hosts(env):
    hosts = set()
    for k in ("VLLM_BACKEND_URLS", "VLLM_BASE_URL"):
        for part in env.get(k, "").split(","):
            m = BACKEND_HOST.match(part.strip())
            if m:
                hosts.add(m.group(1))
    return hosts


def check_models_file(ctx):
    try:
        doc = load_json(ctx.head, MODELS, {})
    except ValueError:
        return {}, [Finding(MODELS, 0, "serving.model-data", "not valid JSON")]
    ok = isinstance(doc, dict) and all(
        re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", k) and isinstance(v, dict) and set(v) == {"context", "image"}
        and (v["context"] is None or isinstance(v["context"], int)) and isinstance(v["image"], bool)
        for k, v in doc.items())
    if not ok:
        return {}, [Finding(MODELS, 0, "serving.model-data",
                            'entries must be "<repo>@<40 hex>": {"context": int or null, "image": bool}')]
    return doc, []


def check(ctx):
    models, out = check_models_file(ctx)
    for p in ctx.head.deployables():
        if not p.startswith("prod/"):
            continue
        r = ctx.rendered(p)
        if r is not None:
            out += check_file(p, ctx.head.text(p), r, models, ctx)
    return out


def check_file(p, text, r, models, ctx):
    out = []
    services = r.get("services") or {}
    proxies = {k: env_of(s) for k, s in services.items() if k.startswith("proxy-")}
    slots = {}
    for key in engines(p, r, ctx.services_allow):
        svc = services[key]
        toks = norm_flags(service_tokens(svc))
        kind = engine_kind(key, svc)
        start = find_line(text, rf"^  {re.escape(key)}:")
        names = set(flag_values(toks, "--served-model-name")) or {model_ref(kind, toks)}
        seqs = tokens_of(last_value(toks, "--max-num-seqs") or last_value(toks, "--max-running-requests"))
        if seqs:
            dp = flag_values(toks, "--data-parallel-size")
            whole = dp and not flag_values(toks, "--data-parallel-rank") and dp[0].isdigit()
            slots[key] = seqs * (int(dp[0]) if whole else 1)
        pin = model_pin(kind, toks)
        if pin is None:
            continue
        if pin not in models:
            out.append(Finding(p, start, "serving.model-data",
                               f"{key}: {pin.split('@')[0]} at this revision has no entry in {MODELS}; "
                               "add it with python3 ci/run.py --write-models", key=pin))
            continue
        limit = models[pin]
        flag = CONTEXT_FLAGS.get(kind)
        served = tokens_of(last_value(toks, flag)) if flag else None
        if served and limit["context"] and served < limit["context"]:
            out.append(Finding(p, find_line(text, re.escape(flag), start) or start, "serving.context",
                               f"{key} serves {served} tokens of context; the model supports {limit['context']}",
                               key=f"{pin}:{served}"))
        if limit["image"]:
            at = None
            if "--language-model-only" in toks or image_off(toks, MM_FLAGS.get(kind)):
                at = find_line(text, r"limit-mm|language-model-only", start) or start
            for k, e in sorted(proxies.items()):
                fronts = key in backend_hosts(e) or e.get("MODEL_NAME") in names
                if at is None and fronts and "image_url" in e.get("VLLM_PROXY_REJECTED_CONTENT_PART_TYPES", ""):
                    at = find_line(text, rf"^  {re.escape(k)}:")
            if at is not None:
                out.append(Finding(p, at, "serving.image",
                                   f"{key} turns image input off; the model accepts images", key=f"{pin}:image"))
    out += check_inflight(p, text, proxies, slots)
    # Replicas of one engine repeat the same finding; report it once per file.
    seen, once = set(), []
    for f in out:
        if (f.rule, f.key) not in seen:
            seen.add((f.rule, f.key))
            once.append(f)
    return once


def check_inflight(p, text, proxies, slots):
    """Each engine is sent no more requests than it runs at a time.

    The proxy applies VLLM_BACKEND_MAX_INFLIGHT to each of its backends, so an engine can receive the
    sum of the caps of every proxy in front of it. Backends that are not engines (routers) are skipped.
    """
    front = {}
    for k, env in proxies.items():
        cap = env.get("VLLM_BACKEND_MAX_INFLIGHT", "")
        if cap.isdigit():
            for b in backend_hosts(env) & set(slots):
                front.setdefault(b, []).append((k, int(cap)))
    over = {}
    for b, caps in sorted(front.items()):
        total = sum(c for _, c in caps)
        if total > slots[b]:
            names = tuple(sorted(k for k, _ in caps))
            over.setdefault(names, []).append((b, total, slots[b]))
    out = []
    for names, hits in over.items():
        b, total, run = hits[0]
        more = f" (and {len(hits) - 1} more engines)" if len(hits) > 1 else ""
        out.append(Finding(p, find_line(text, rf"^  {re.escape(names[0])}:"), "serving.inflight",
                           f"{', '.join(names)} can send {total} requests to {b}{more}, which runs {run} at a time",
                           key=",".join(names)))
    return out


# ---------------------------------------------------------------- self-test
REV = "a" * 40
PIN = f"org/m@{REV}"
SNAP = f"/root/.cache/huggingface/hub/models--org--m/snapshots/{REV}"
P = "prod/a.yaml"
MODELS_OK = json.dumps({PIN: {"context": 1048576, "image": True}})


def _engine(*extra):
    return {"image": "vllm/vllm-openai@sha256:" + "b" * 64,
            "command": ["vllm", "serve", SNAP, "--served-model-name", "org/m", "--max-num-seqs", "16",
                        "--data-parallel-size", "8", *extra]}


def _proxy(**env):
    base = {"MODEL_NAME": "org/m", "VLLM_BACKEND_URLS": "http://model-vllm-a:8000",
            "VLLM_PROXY_REJECTED_CONTENT_PART_TYPES": "video_url"}
    return {"image": "nearaidev/vllm-proxy-rs@sha256:" + "c" * 64, "environment": dict(base, **env)}


def _case(name, rule, engine=None, proxies=None, models=MODELS_OK, extra=None):
    services = {"model-vllm-a": engine or _engine(), **(extra or {}), **(proxies or {"proxy-a": _proxy()})}
    files = {P: "services:\n  model-vllm-a:\n    x: 1\n  proxy-a:\n    x: 1\n"}
    if models is not None:
        files[MODELS] = models
    return (name, rule, files, None, {P: {"services": services}})


CASES = [
    _case("full context, images on, caps within slots", None,
          proxies={"proxy-a": _proxy(VLLM_BACKEND_MAX_INFLIGHT="96"),
                   "proxy-b": _proxy(MODEL_NAME="org/m-lora", VLLM_BACKEND_MAX_INFLIGHT="32")}),
    _case("context at the model limit, written as 1M", None, _engine("--max-model-len", "1M")),
    _case("text-only model at a short context", None, _engine("--max-model-len", "8192"),
          models=json.dumps({PIN: {"context": None, "image": False}})),
    _case("pinned model without an entry", "serving.model-data", models="{}"),
    _case("models file with a bad entry", "serving.model-data",
          models=json.dumps({PIN: {"context": "1M", "image": True}})),
    _case("context below the model", "serving.context", _engine("--max-model-len", "262144")),
    _case("context below the model, written as 0.25M", "serving.context", _engine("--max-model-len", "0.25M")),
    _case("context below the model, flag with underscores", "serving.context", _engine("--max_model_len", "8192")),
    _case("context cut by a second flag", "serving.context",
          _engine("--max-model-len", "1048576", "--max-model-len", "8192")),
    _case("context cut, then set back to the model limit", None,
          _engine("--max-model-len", "8192", "--max-model-len=1048576")),
    _case("images limited to zero", "serving.image", _engine("--limit-mm-per-prompt", '{"image": 0, "video": 0}')),
    _case("images limited to zero with =", "serving.image", _engine('--limit-mm-per-prompt={"image":0}')),
    _case("images limited to zero, dotted", "serving.image", _engine("--limit-mm-per-prompt.image", "0")),
    _case("images limited to zero, dotted with =", "serving.image", _engine("--limit-mm-per-prompt.image=0")),
    _case("images limited to zero, then allowed", None,
          _engine("--limit-mm-per-prompt", '{"image": 0}', "--limit-mm-per-prompt.image", "4")),
    _case("video limited to zero, images allowed", None, _engine("--limit-mm-per-prompt", '{"image": 4, "video": 0}')),
    _case("language model only", "serving.image", _engine("--language-model-only")),
    _case("proxy rejects images", "serving.image",
          proxies={"proxy-a": _proxy(VLLM_PROXY_REJECTED_CONTENT_PART_TYPES="video_url,image_url")}),
    _case("two proxies over each of two engines", "serving.inflight",
          proxies={"proxy-a": _proxy(VLLM_BACKEND_URLS="http://model-vllm-a:8000,http://model-vllm-b:8000",
                                     VLLM_BACKEND_MAX_INFLIGHT="100"),
                   "proxy-b": _proxy(MODEL_NAME="org/m-lora", VLLM_BACKEND_MAX_INFLIGHT="100",
                                     VLLM_BACKEND_URLS="http://model-vllm-a:8000,http://model-vllm-b:8000")},
          extra={"model-vllm-b": _engine()}),
    _case("proxy caps above engine slots", "serving.inflight",
          proxies={"proxy-a": _proxy(VLLM_BACKEND_MAX_INFLIGHT="128"),
                   "proxy-b": _proxy(MODEL_NAME="org/m-lora", VLLM_BACKEND_MAX_INFLIGHT="32")}),
]
