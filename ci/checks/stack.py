"""stack: engine isolation, serving flags, proxy wiring, registrar auth and OTel labels.

The checks read the render with `interpolate=False`: anchors are resolved, while the deploy-time
markers and `$$` escapes stay as written.
"""

import copy
import json
import os
import re
import shlex

from nginx import NGINX_COMMENT, PROXY_PASS
from privacy import SENTINEL
from common import (
    SERVICES, Finding, YamlError, engine_kind, flag_values, parse_yaml, service_tokens, variable_upstreams,
)

RULES = [
    "stack.engine-network", "stack.engine-member", "stack.engine-backend", "stack.engine-pending",
    "stack.proxy-depends", "stack.proxy-env", "stack.registrar-auth",
    "stack.otel-collector", "stack.otel-logs", "stack.otel-scrape", "stack.dcgm-csv", "stack.node-exporter",
    "stack.engine-cache-report", "stack.engine-prefix-cache", "stack.engine-metrics", "stack.engine-uva",
    "stack.engine-shared-kv", "stack.proxy-usage", "stack.proxy-model", "stack.proxy-nofile", "stack.config-variant",
]
DIFF_RULES = ["stack.config-variant"]

ENGINE_IMAGE = re.compile(r"^(docker\.io/)?(lmsysorg/sglang|vllm/vllm-openai|nearaidev/sglang|nearaidev/vllm)[@:]")
PROXY_IMAGE = re.compile(r"^(docker\.io/)?nearaidev/vllm-proxy-rs[@:]")
PROXY_IMAGE_PREFIX = "nearaidev/vllm-proxy-rs"
COLLECTOR_IMAGE = re.compile(r"^(docker\.io/)?otel/opentelemetry-collector-contrib[@:]")
PROBE_IMAGE = re.compile(r"^(docker\.io/)?curlimages/curl[@:]")
BACKEND_ENV = ("VLLM_BACKEND_URLS", "VLLM_BASE_URL")
BACKEND_URL = re.compile(r"(?:\w+://)?(\[[^\]]+\]|[^:/\[\]$]+)(?::\d+)?(?:/.*)?")
LOOPBACK = re.compile(r"(127\.0\.0\.1|localhost):\d+")
FORBIDDEN_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")

REQUIRED_PROXY_ENV = ("WEB_CONTEXT_SEARCH_API_KEY",)
ALLOWED_WEB_CONTEXT_SEARCH_URLS = (
    "${WEB_CONTEXT_SEARCH_URL}",
    "https://api.search.brave.com/res/v1/llm/context",
)
REQUIRED_PROD_PROXY_ENV = {
    "VLLM_PROXY_INLINE_MEDIA": "${VLLM_PROXY_INLINE_MEDIA:-1}",
    "VLLM_PROXY_REJECTED_CONTENT_PART_TYPES": "${VLLM_PROXY_REJECTED_CONTENT_PART_TYPES:-video_url}",
}
PROXY_TOKEN_ENV = "${PROXY_TOKEN}"
AUTH_HEADER = "Authorization: Bearer $$INFERENCE_TOKEN"
INFERENCE_TOKEN = 'INFERENCE_TOKEN="$${PROXY_TOKEN}"'

REQUIRED_COLLECTOR_ENV = ("MONITORING_INGEST_TOKEN", "CVM_NAME", "CVM_HOST", "DD_HOSTNAME", "ENV", "HOST_IP")
DATADOG_AGENT_CHECK_LABELS = ("com.datadoghq.ad.check_names", "com.datadoghq.ad.init_configs",
                              "com.datadoghq.ad.instances")
REQUIRED_LOG_TAGS = ("deployment", "env", "host", "ip")
REQUIRED_OTEL_SCRAPE_LABELS = (
    "nearai.otel.service", "nearai.otel.source", "nearai.otel.container_name", "nearai.otel.model",
    "nearai.otel.deployment", "nearai.otel.env", "nearai.otel.host", "nearai.otel.host_machine",
    "nearai.otel.cvm_name", "nearai.otel.ip", "nearai.otel.port", "nearai.otel.path",
)
OPTIONAL_SCRAPE_TAGS = ("model_path", "precision", "instance", "replica")

DCGM_IMAGE = re.compile(r"^(nvcr\.io/nvidia/k8s/)?dcgm-exporter[@:]")
DCGM_FIELD = re.compile(r"^DCGM_(FI|EXP)_[A-Z0-9_]+$")
NODE_EXPORTER_IMAGE = re.compile(r"^(docker\.io/)?prom/node-exporter[@:]")
# The reviewed node-exporter collectors; any other one needs a review of the series it adds.
NODE_EXPORTER_COLLECTORS = ("cpu", "stat", "loadavg", "meminfo", "vmstat", "pressure")

# Serving engines: switches that billing, metrics and the cached-token report depend on, per engine kind.
# (kind, switch, state when the command leaves it out, state it must end in, rule, key suffix, message).
SERVING_SWITCHES = [
    ("vllm", "--enable-prompt-tokens-details", False, True, "stack.engine-cache-report", "cache-report",
     "must set --enable-prompt-tokens-details so usage reports cached tokens"),
    ("sglang", "--enable-cache-report", False, True, "stack.engine-cache-report", "cache-report",
     "must set --enable-cache-report so usage reports cached tokens"),
    ("vllm", "--enable-prefix-caching", True, True, "stack.engine-prefix-cache", "prefix-cache",
     "turns the prefix cache off"),
    ("sglang", "--disable-radix-cache", False, False, "stack.engine-prefix-cache", "prefix-cache",
     "turns the prefix cache off"),
    ("sglang", "--enable-metrics", False, True, "stack.engine-metrics", "metrics", "must set --enable-metrics"),
]
TRUE_WORDS, FALSE_WORDS = ("true", "1", "yes"), ("false", "0", "no")
# Services on an engine image that do not serve a model.
ROUTER_FLAGS = {"--prefill", "--decode"}
ROUTER_PROGRAM = re.compile(r"(^|[/.\s])(vllm[-_]router|sglang[-_]router|launch_router)\b")
HELPER_PROGRAMS = ("sh", "bash", "python", "python3", "hf", "huggingface-cli")
NGINX_IMAGE = re.compile(r"^(docker\.io/)?(library/)?nginx[@:]")
UPSTREAM_SERVER = re.compile(r"\bupstream\s+[\w.-]+\s*\{([^}]*)\}")
UPSTREAM_HOST = re.compile(r"\bserver\s+(?:\w+://)?([A-Za-z0-9_.-]+)(?::\d+)?")
ENGINE_SERVER = re.compile(r"\b(vllm serve|sglang serve|sglang\.launch_server|vllm\.entrypoints)\b")
POOLING_FLAGS = ("--is-embedding",)
POOLING_VALUES = {"--runner": ("pooling",), "--task": ("embed", "embedding", "score", "classify", "reward")}
USAGE_TOKEN_ENV = "${CLOUD_API_USAGE_TOKEN}"
MIN_PROXY_NOFILE = 65535
CONFIG_VARIANT = "nearai.otel.config_variant"


def _s(v):
    return "" if v is None else str(v)


def as_list(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def env_of(svc):
    """Environment as {name: value}; a value is None when the entry has no `=`."""
    env = svc.get("environment") or []
    if isinstance(env, dict):
        return {k: None if v is None else str(v) for k, v in env.items()}
    out = {}
    for entry in env:
        key, sep, value = str(entry).partition("=")
        out[key] = value if sep else None
    return out


def nets_of(svc):
    nets = svc.get("networks")
    if isinstance(nets, dict):
        return [str(k) for k in nets]
    return [str(n) for n in as_list(nets)]


def image_of(svc):
    return _s(svc.get("image"))


def config_text(model, name):
    return ((model.get("configs") or {}).get(name) or {}).get("content")


def config_sources(svc):
    out = []
    for entry in as_list(svc.get("configs")):
        source = entry.get("source") if isinstance(entry, dict) else entry
        if source is not None:
            out.append(str(source))
    return out


def load_config(text):
    """Parse an embedded collector or scrape config; `$$` is compose's escape for `$`."""
    return parse_yaml(text.replace("$$", "$"))


# ---------------------------------------------------------------- engine isolation

def proxy_backends(path, services, out):
    """Service names that proxies send requests to, through VLLM_BACKEND_URLS or VLLM_BASE_URL."""
    by_container = {_s(s.get("container_name")): n for n, s in services.items()}
    found = []
    for name, svc in services.items():
        if not PROXY_IMAGE.match(image_of(svc)):
            continue
        env = env_of(svc)
        for key in BACKEND_ENV:
            if not env.get(key):
                continue
            for raw in env[key].split(","):
                url = raw.strip()
                m = BACKEND_URL.fullmatch(url)
                host = m.group(1) if m else None
                backend = host if host in services else by_container.get(host)
                if backend is None:
                    out.append(Finding(path, 0, "stack.engine-backend",
                                       f"services.{name}: a backend URL does not name a service in this file",
                                       key=f"{name}:{url}"))
                else:
                    found.append(backend)
    return found


def internal(networks, net):
    """Compose creates the network as internal; an external network keeps whatever it already is."""
    cfg = networks.get(net) or {}
    return cfg.get("internal") is True and not cfg.get("external")


def shared_netns(svc, services):
    """The service whose network namespace `svc` joins (`service:<name>` or `container:<name>`), else None."""
    kind, sep, target = _s(svc.get("network_mode")).partition(":")
    if not sep or kind not in ("service", "container"):
        return None
    if kind == "container":
        target = next((n for n, s in services.items() if _s(s.get("container_name")) == target), target)
    return target


def netns_nets(svc, services):
    """Networks of the namespace `svc` runs in: its own, or those of the service it joins."""
    holder = shared_netns(svc, services)
    return nets_of(services.get(holder) or {}) if holder else nets_of(svc)


def holder_aliases(svc):
    """Network aliases a service carries; engines in its namespace are reached by these names."""
    nets = svc.get("networks")
    if not isinstance(nets, dict):
        return set()
    return {_s(a) for cfg in nets.values() for a in as_list((cfg or {}).get("aliases"))}


def holder_errors(name, services, networks):
    """Engines may share one network namespace, held by a sidecar on internal networks only."""
    holder = services.get(name)
    if holder is None or not name.startswith("sidecar-"):
        return ["may join only the network namespace of a sidecar-* service in this file"]
    out = []
    image = image_of(holder)
    if ENGINE_IMAGE.match(image) or PROXY_IMAGE.match(image) or COLLECTOR_IMAGE.match(image):
        out.append(f"namespace holder {name} must not run an engine, proxy or collector image")
    if not nets_of(holder):
        out.append(f"namespace holder {name} must list its networks explicitly")
    for key, msg in (("network_mode", "must not set network_mode"), ("ports", "must not publish ports"),
                     ("privileged", "must not be privileged")):
        if holder.get(key):
            out.append(f"namespace holder {name} {msg}")
    for net in nets_of(holder):
        if not internal(networks, net):
            out.append(f"namespace holder {name}: network {net} is not internal")
    return out


def engine_errors(name, svc, networks, services):
    out = []
    holder = shared_netns(svc, services)
    if holder is not None:
        out += holder_errors(holder, services, networks)
        if name not in holder_aliases(services.get(holder) or {}):
            out.append(f"namespace holder {holder} must carry {name} as a network alias")
        if "networks" in svc:
            out.append("must not list networks when it joins a namespace")
    else:
        nets = nets_of(svc)
        if not nets:
            out.append("must list its networks explicitly")
        if "network_mode" in svc:
            out.append("network_mode is not allowed")
        for net in nets:
            if not internal(networks, net):
                out.append(f"network {net} is not internal")
    if "ports" in svc:
        out.append("must not publish ports")
    env = env_of(svc)
    for key in FORBIDDEN_ENV:
        if key in env:
            out.append(f"{key} must not be set")
    if env.get("HF_HUB_OFFLINE") != "1":
        out.append("HF_HUB_OFFLINE must be the literal 1")
    return out


def otlp_endpoints(config):
    receivers = config.get("receivers") if isinstance(config, dict) else None
    out = []
    for name, receiver in (receivers or {}).items():
        if _s(name).split("/")[0] != "otlp":
            continue
        for protocol, settings in (((receiver or {}).get("protocols")) or {}).items():
            out.append((protocol, _s((settings or {}).get("endpoint"))))
    return out


def collector_configs(model, svc, out, path, name):
    configs = []
    for source in config_sources(svc):
        text = config_text(model, source)
        if not text:
            continue
        try:
            configs.append(load_config(text))
        except YamlError:
            out.append(Finding(path, 0, "stack.engine-member",
                               f"services.{name}: collector config {source} is not readable",
                               key=f"{name}:{source}"))
    return configs


def check_members(path, model, services, detected, engines, holders, engine_nets, out):
    for name, svc in services.items():
        if name in engines or name in holders:
            continue
        if shared_netns(svc, services) in set(detected) | holders and name not in detected:
            out.append(Finding(path, 0, "stack.engine-member",
                               f"{path}: services.{name}: must not join an engine network namespace",
                               key=f"{path}: services.{name}:netns"))
            continue
        nets = netns_nets(svc, services)
        shared = [n for n in nets if n in engine_nets]
        if not shared:
            continue
        where = f"{path}: services.{name}"
        image = image_of(svc)
        if PROXY_IMAGE.match(image):
            continue
        if COLLECTOR_IMAGE.match(image):
            for config in collector_configs(model, svc, out, path, name):
                for protocol, endpoint in otlp_endpoints(config):
                    if not LOOPBACK.fullmatch(endpoint):
                        out.append(Finding(path, 0, "stack.engine-member",
                                           f"{where}: OTLP {protocol} receiver must listen on loopback",
                                           key=f"{where}:{protocol}"))
        elif PROBE_IMAGE.match(image):
            if any(n not in engine_nets for n in nets):
                out.append(Finding(path, 0, "stack.engine-member",
                                   f"{where}: the probe must join engine networks only", key=f"{where}:probe"))
        else:
            out.append(Finding(path, 0, "stack.engine-member",
                               f"{where}: not allowed on engine network {', '.join(shared)}", key=f"{where}:net"))


def check_isolation(path, model, pending, out):
    services = model.get("services") or {}
    networks = model.get("networks") or {}
    backends = set(proxy_backends(path, services, out))
    detected = {n: s for n, s in services.items() if ENGINE_IMAGE.match(image_of(s)) or n in backends}
    for name in sorted(pending):
        if name not in detected:
            out.append(Finding(path, 0, "stack.engine-pending",
                               f"{path}: pending service {name} is not an engine in this file", key=name))
        elif not engine_errors(name, detected[name], networks, services):
            out.append(Finding(path, 0, "stack.engine-pending",
                               f"{path}: pending service {name} follows the contract now; remove its pending mark",
                               key=name))
    if not detected:
        out.append(Finding(path, 0, "stack.engine-network", f"{path}: no engine service found", key="none"))
    engines = {n: s for n, s in detected.items() if n not in pending}
    holders = {shared_netns(s, services) for s in detected.values()} - {None}
    engine_nets = {net for s in engines.values() for net in netns_nets(s, services)}
    check_members(path, model, services, detected, engines, holders, engine_nets, out)
    for holder in sorted(h for h in holders if h in services):
        joiners = {n for n, s in detected.items() if shared_netns(s, services) == holder}
        if holder_aliases(services[holder]) - joiners:
            out.append(Finding(path, 0, "stack.engine-network",
                               f"{path}: services.{holder}: a network alias names no engine in its namespace",
                               key=f"{holder}:alias"))
    for name, svc in sorted(engines.items()):
        for msg in engine_errors(name, svc, networks, services):
            out.append(Finding(path, 0, "stack.engine-network", f"{path}: services.{name}: {msg}",
                               key=f"{name}:{msg}"))


# ---------------------------------------------------------------- proxies

def is_proxy_name(name):
    return name == "proxy-nginx" or name.startswith(("proxy-", "vllm-proxy-"))


def is_model_name(name):
    return name == "model-downloader" or name.startswith("model-")


def proxy_upstreams(model, svc):
    out = []
    for source in config_sources(svc):
        text = config_text(model, source) or ""
        out += re.findall(r"proxy_pass\s+http://([A-Za-z0-9_.-]+)(?::\d+)?", text) + variable_upstreams(text)
    return list(dict.fromkeys(out))


def check_proxy_depends(path, model, services, out):
    for name, svc in services.items():
        deps_raw = svc.get("depends_on")
        deps = [str(d) for d in deps_raw] if isinstance(deps_raw, dict) else [str(d) for d in as_list(deps_raw)]
        if is_proxy_name(name):
            bad = [d for d in deps if is_model_name(d)]
            if bad:
                out.append(Finding(path, 0, "stack.proxy-depends",
                                   f"{path}: services.{name}.depends_on must not include model services: "
                                   f"{', '.join(bad)}", key=name))
        if name in ("nginx", "proxy-nginx"):
            missing = [u for u in proxy_upstreams(model, svc) if u in services and is_proxy_name(u) and u not in deps]
            if missing:
                out.append(Finding(path, 0, "stack.proxy-depends",
                                   f"{path}: services.{name}.depends_on missing proxy_pass upstreams: "
                                   f"{', '.join(missing)}", key=name))


def check_proxy_env(path, services, out):
    for name, svc in services.items():
        env = env_of(svc)
        is_proxy = ("MODEL_NAME" in env and "CLOUD_API_URL" in env) or \
            (path.startswith("prod/") and image_of(svc).removeprefix("docker.io/").startswith(PROXY_IMAGE_PREFIX))
        if not is_proxy:
            continue
        if path.startswith("prod/"):
            for var, expected in REQUIRED_PROD_PROXY_ENV.items():
                actual = env.get(var)
                if actual == expected:
                    continue
                problem = "is missing" if actual is None else "has another value"
                out.append(Finding(path, 0, "stack.proxy-env",
                                   f'{path}: services.{name}.environment {var} {problem}, expected "{expected}"',
                                   key=f"{name}:{var}"))
        missing = [v for v in REQUIRED_PROXY_ENV if env.get(v) != "${" + v + "}"]
        if env.get("WEB_CONTEXT_SEARCH_URL") not in ALLOWED_WEB_CONTEXT_SEARCH_URLS:
            missing.append("WEB_CONTEXT_SEARCH_URL")
        if missing:
            out.append(Finding(path, 0, "stack.proxy-env",
                               f"{path}: services.{name}.environment missing {', '.join(missing)}", key=name))


# ---------------------------------------------------------------- registrar

def curl_blocks(script):
    lines = script.splitlines(keepends=True)
    blocks, i = [], 0
    while i < len(lines):
        if "curl " not in lines[i]:
            i += 1
            continue
        block = lines[i]
        while block.splitlines(keepends=True)[-1].rstrip().endswith("\\") and i + 1 < len(lines):
            i += 1
            block += lines[i]
        blocks.append(block)
        i += 1
    return blocks


def registrar_probe_blocks(script):
    ready_requires_auth = 'READY_URL="http://' in script
    return [b for b in curl_blocks(script)
            if "/v1/chat/completions" in b or "/v1/models" in b or (ready_requires_auth and "$$READY_URL" in b)]


def check_registrar(path, model, services, out):
    for name in sorted(n for n in services if n.startswith("model-proxy-registrar")):
        check_registrar_auth(path, model, name, services[name], out)


def check_registrar_auth(path, model, name, registrar, out):
    script = "\n".join(t for t in (config_text(model, s) for s in config_sources(registrar)) if t)
    blocks = registrar_probe_blocks(script)
    if not blocks:
        return
    if env_of(registrar).get("PROXY_TOKEN") != PROXY_TOKEN_ENV:
        out.append(Finding(path, 0, "stack.registrar-auth",
                           f"{path}: services.{name}.environment must pass PROXY_TOKEN through",
                           key=f"{name}:env"))
    if INFERENCE_TOKEN not in script:
        out.append(Finding(path, 0, "stack.registrar-auth",
                           f"{path}: services.{name}: the script does not take INFERENCE_TOKEN from PROXY_TOKEN",
                           key=f"{name}:token"))
    for i, block in enumerate(blocks):
        if AUTH_HEADER not in block:
            out.append(Finding(path, 0, "stack.registrar-auth",
                               f"{path}: services.{name}: inference probe {i + 1} has no bearer Authorization header",
                               key=f"{name}:probe-{i}"))


# ---------------------------------------------------------------- OTel

def tag_map(tags):
    out = {}
    for tag in as_list(tags):
        key, sep, value = _s(tag).partition(":")
        if key and sep:
            out[key] = value
    return out


# A plain `listen <port>;` and the proxy it forwards to: `proxy_pass <url>;`, or `set $v <url>;` followed
# by `proxy_pass $v;` for an upstream resolved per request.
PUBLIC_PORT = re.compile(
    r"listen\s+(?P<port>\d+);(?:(?!listen\s+\d+;).)*?(?:"
    r"proxy_pass\s+http://(?P<static>[^:;]+):8000;"
    r"|set\s+(?P<var>\$\$?\w+)\s+http://(?P<dynamic>[^:;]+):8000;(?:(?!listen\s+\d+;).)*?proxy_pass\s+(?P=var);)",
    re.S)


def public_ports_by_proxy(model):
    content = config_text(model, "nginx_conf") or ""
    out = {}
    for m in PUBLIC_PORT.finditer(content):
        out.setdefault(m["static"] or m["dynamic"], m["port"])
    return out


def expected_public_ports(model, services):
    proxy_ports = public_ports_by_proxy(model)
    expected = dict(proxy_ports)
    for name, svc in services.items():
        if name not in proxy_ports:
            continue
        env = env_of(svc)
        urls = ",".join(env[k] for k in ("VLLM_BASE_URL", "VLLM_BACKEND_URLS") if env.get(k) is not None)
        for backend in re.findall(r"http:\/\/([^:\/,]+):\d+", urls):
            expected.setdefault(backend, proxy_ports[name])
    return expected


def check_otel_collector(path, model, services, out):
    collector = services.get("otelcol-contrib")
    volumes = model.get("volumes") or {}
    if collector is None:
        out.append(Finding(path, 0, "stack.otel-collector",
                           f"{path}: services.otelcol-contrib: missing app collector service", key="service"))
    text = config_text(model, "otelcol_app_config")
    if not text:
        out.append(Finding(path, 0, "stack.otel-collector",
                           f"{path}: configs.otelcol_app_config: missing app collector config", key="config"))
    if "otelcol_app_storage" not in volumes:
        out.append(Finding(path, 0, "stack.otel-collector",
                           f"{path}: volumes.otelcol_app_storage: missing app collector storage volume",
                           key="volume"))
    if collector is not None:
        env = env_of(collector)
        for var in REQUIRED_COLLECTOR_ENV:
            value = env.get(var)
            if value is None or "${" + var + ":-" not in value:
                out.append(Finding(path, 0, "stack.otel-collector",
                                   f"{path}: services.otelcol-contrib.environment: missing soft-default marker "
                                   f"for {var}", key=var))
    if not text:
        return
    try:
        cfg = load_config(text)
    except YamlError:
        out.append(Finding(path, 0, "stack.otel-collector",
                           f"{path}: configs.otelcol_app_config: invalid collector config", key="parse"))
        return
    where = f"{path}: configs.otelcol_app_config.exporters.otlphttp/gateway"
    exporter = ((cfg or {}).get("exporters") or {}).get("otlphttp/gateway")
    if exporter is None:
        out.append(Finding(path, 0, "stack.otel-collector", f"{where}: missing otlphttp/gateway exporter",
                           key="exporter"))
        return
    queue = exporter.get("sending_queue")
    if queue is None:
        out.append(Finding(path, 0, "stack.otel-collector", f"{where}.sending_queue: missing sending_queue configuration",
                           key="queue"))
        return
    consumers = queue.get("num_consumers")
    if isinstance(consumers, int) and not isinstance(consumers, bool) and consumers == 1:
        return
    if isinstance(consumers, str) and consumers.strip() == "1":
        return
    out.append(Finding(path, 0, "stack.otel-collector",
                       f"{where}.sending_queue.num_consumers: must be 1 to preserve cumulative metric request order",
                       key="consumers"))


def check_otel_logs(path, services, out):
    """Log labels per service; returns the parsed tags of every service that has one."""
    tags_by_service = {}
    for name, svc in services.items():
        labels = svc.get("labels") or {}
        for key in DATADOG_AGENT_CHECK_LABELS:
            if key in labels:
                out.append(Finding(path, 0, "stack.otel-logs",
                                   f"{path}: services.{name}.labels.{key}: Datadog Agent check labels are removed; "
                                   "use nearai.otel.scrape and an otelcol_app_config scrape target",
                                   key=f"{name}:{key}"))
        raw = labels.get("com.datadoghq.ad.logs")
        if raw is None:
            continue
        where = f"{path}: services.{name}.labels.com.datadoghq.ad.logs"
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = None
        if not (isinstance(parsed, list) and parsed and isinstance(parsed[0], dict)):
            out.append(Finding(path, 0, "stack.otel-logs", f"{where}: invalid JSON", key=f"{name}:json"))
            continue
        cfg = parsed[0]
        source, service_label = cfg.get("source"), cfg.get("service")
        tags = tag_map(cfg.get("tags"))
        if _s(source) == "":
            out.append(Finding(path, 0, "stack.otel-logs", f"{where}: missing source", key=f"{name}:source"))
        if _s(service_label) == "":
            out.append(Finding(path, 0, "stack.otel-logs", f"{where}: missing service", key=f"{name}:service"))
        for key in REQUIRED_LOG_TAGS:
            if key not in tags:
                out.append(Finding(path, 0, "stack.otel-logs", f"{where}: missing {key}: tag", key=f"{name}:{key}"))
        if name != "otelcol-contrib" and "model" not in tags:
            out.append(Finding(path, 0, "stack.otel-logs", f"{where}: missing model: tag", key=f"{name}:model"))
        otel_source = labels.get("nearai.otel.source")
        if otel_source is not None and source != otel_source:
            out.append(Finding(path, 0, "stack.otel-logs",
                               f"{where}: source does not match nearai.otel.source",
                               key=f"{name}:otel-source"))
        otel_service = labels.get("nearai.otel.service")
        if otel_service is not None and service_label != otel_service:
            out.append(Finding(path, 0, "stack.otel-logs",
                               f"{where}: service does not match nearai.otel.service", key=f"{name}:otel-service"))
        tags_by_service[name] = tags
    return tags_by_service


def scrape_targets(config):
    parsed = parse_yaml(config) or {}
    prom = ((parsed.get("receivers") or {}).get("prometheus/apps")) or {}
    targets = {}
    for scrape in as_list((prom.get("config") or {}).get("scrape_configs")):
        for static in as_list(scrape.get("static_configs")):
            for target in as_list(static.get("targets")):
                name = _s(target).split(":", 1)[0]
                targets[name] = {"target": target, "metrics_path": scrape.get("metrics_path"),
                                 "labels": static.get("labels") or {}}
    return targets


def check_otel_scrape(path, model, services, tags_by_service, out):
    config = config_text(model, "otelcol_app_config")
    if not config:
        return
    where = f"{path}: configs.otelcol_app_config"
    if "datadog-agent:4317" in config or "otlp/datadog_agent" in config:
        out.append(Finding(path, 0, "stack.otel-scrape",
                           f"{where}: standalone inference compose files must not export OTLP to the agent",
                           key="agent-export"))
    try:
        targets = scrape_targets(config)
    except YamlError:
        out.append(Finding(path, 0, "stack.otel-scrape", f"{where}: invalid collector config", key="parse"))
        return
    expected_ports = expected_public_ports(model, services)
    scrape_services = set()
    for name, svc in services.items():
        labels = svc.get("labels") or {}
        if _s(labels.get("nearai.otel.scrape")) != "true":
            continue
        scrape_services.add(name)
        for key in REQUIRED_OTEL_SCRAPE_LABELS:
            if _s(labels.get(key)) == "":
                out.append(Finding(path, 0, "stack.otel-scrape", f"{path}: services.{name}.labels: missing {key}",
                                   key=f"{name}:{key}"))
        target = targets.get(name)
        if target is None:
            out.append(Finding(path, 0, "stack.otel-scrape", f"{where}: missing scrape target for {name}",
                               key=f"{name}:target"))
            continue
        expected_target = f"{name}:{_s(labels.get('nearai.otel.port'))}"
        if _s(target["target"]) != expected_target:
            out.append(Finding(path, 0, "stack.otel-scrape",
                               f"{where}: {name} scrape target does not match its service and nearai.otel.port",
                               key=f"{name}:target-value"))
        if target["metrics_path"] != labels.get("nearai.otel.path"):
            out.append(Finding(path, 0, "stack.otel-scrape",
                               f"{where}: {name} metrics_path does not match nearai.otel.path", key=f"{name}:path"))
        tlabels = target["labels"]
        expected_labels = {
            "service": labels.get("nearai.otel.service"), "source": labels.get("nearai.otel.source"),
            "container_name": labels.get("nearai.otel.container_name") or name,
            "model": labels.get("nearai.otel.model"), "deployment": labels.get("nearai.otel.deployment"),
            "env": labels.get("nearai.otel.env"), "host": labels.get("nearai.otel.host"),
            "host_machine": labels.get("nearai.otel.host_machine"), "cvm_name": labels.get("nearai.otel.cvm_name"),
            "ip": labels.get("nearai.otel.ip"),
        }
        for key, expected in expected_labels.items():
            if _s(expected) == "" or tlabels.get(key) == expected:
                continue
            out.append(Finding(path, 0, "stack.otel-scrape",
                               f"{where}: {name} {key} label does not match nearai.otel.{key}",
                               key=f"{name}:{key}"))
        log_tags = tags_by_service.get(name) or {}
        for key in OPTIONAL_SCRAPE_TAGS:
            expected = log_tags.get(key)
            if expected is None or tlabels.get(key) == expected:
                continue
            out.append(Finding(path, 0, "stack.otel-scrape",
                               f"{where}: {name} {key} label does not match its log tag",
                               key=f"{name}:opt-{key}"))
        expected_port = expected_ports.get(name)
        if expected_port is None:
            expected_port = log_tags.get("port")
        if expected_port is None:
            expected_port = labels.get("nearai.otel.port")
        if expected_port is not None and tlabels.get("port") != expected_port:
            out.append(Finding(path, 0, "stack.otel-scrape",
                               f"{where}: {name} port label does not match the public port",
                               key=f"{name}:port"))
    for name in sorted(set(targets) - scrape_services):
        out.append(Finding(path, 0, "stack.otel-scrape",
                           f"{where}: extra scrape target {name} has no nearai.otel.scrape=true service",
                           key=f"{name}:extra"))


def check_dcgm_csv(path, model, services, out):
    """Every counter line of a DCGM exporter csv is `DCGM_<FI|EXP>_<name>, <type>, <help>`: the exporter's parser
    rejects any other field count, which includes a comma in the help text."""
    for name, svc in services.items():
        if not DCGM_IMAGE.match(image_of(svc)):
            continue
        for source in config_sources(svc):
            text = config_text(model, source)
            if text is None:
                out.append(Finding(path, 0, "stack.dcgm-csv",
                                   f"{path}: services.{name} config {source} has no inline content, "
                                   "so its counter list cannot be checked",
                                   key=f"{name}:{source}:no-content"))
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                fields = line.split(",")
                if len(fields) != 3 or not DCGM_FIELD.match(fields[0].strip()):
                    out.append(Finding(path, 0, "stack.dcgm-csv",
                                       f"{path}: services.{name} config {source} line {n} is not "
                                       "`DCGM_FI_<name>, <type>, <help>` (or DCGM_EXP_) with exactly 3 fields",
                                       key=f"{name}:{source}:{line}"))


def _argv(value):
    """Split a compose command or entrypoint into words, including words inside list items such as `sh -c` scripts."""
    words = []
    for part in ([value] if isinstance(value, str) else [_s(t) for t in as_list(value)]):
        try:
            words += shlex.split(part)
        except ValueError:
            words += part.split()
    return words


def check_node_exporter(path, services, out):
    """Only the reviewed collectors run, with the defaults turned off."""
    for name, svc in services.items():
        if not NODE_EXPORTER_IMAGE.match(image_of(svc)):
            continue
        flags = _argv(svc.get("entrypoint")) + _argv(svc.get("command"))
        if "--collector.disable-defaults" not in flags and "--collector.disable-defaults=true" not in flags:
            out.append(Finding(path, 0, "stack.node-exporter",
                               f"{path}: services.{name} must set --collector.disable-defaults",
                               key=f"{name}:defaults"))
        for flag in flags:
            m = re.match(r"--collector\.([a-z0-9_-]+)(=.*)?$", flag)
            if m and m.group(1) != "disable-defaults" and m.group(1) not in NODE_EXPORTER_COLLECTORS:
                out.append(Finding(path, 0, "stack.node-exporter",
                                   f"{path}: services.{name} enables collector {m.group(1)} outside the reviewed list",
                                   key=f"{name}:{m.group(1)}"))


# ---------------------------------------------------------------- serving engines

def engine_image(svc):
    """The engine image a service runs, pulled by digest or the base of an inline build; "" otherwise."""
    if ENGINE_IMAGE.match(image_of(svc)):
        return image_of(svc)
    build = svc.get("build") or {}
    inline = build.get("dockerfile_inline") if isinstance(build, dict) else None
    bases = re.findall(r"(?mi)^\s*FROM\s+(?:--\S+\s+)*(\S+)", _s(inline))
    return next((b for b in bases if ENGINE_IMAGE.match(b)), "")


def is_router(toks):
    """A P/D or load-balancing router: it forwards requests to engines and loads no model."""
    return bool(set(toks) & ROUTER_FLAGS) or any(ROUTER_PROGRAM.search(t) for t in toks)


def is_helper(toks):
    """A shell, Python or download command that does not start an engine server."""
    if not toks or os.path.basename(toks[0]) not in HELPER_PROGRAMS:
        return False
    return not ENGINE_SERVER.search(" ".join(toks))


def is_serving_engine(name, svc):
    """A service on an engine image that serves a model: not a router, helper or the model downloader."""
    if name == "model-downloader" or not engine_image(svc):
        return False
    toks = service_tokens(svc)
    return not is_router(toks) and not is_helper(toks)


def _has_flag(toks, flags):
    return any(t in flags for t in toks)


def norm_flags(toks):
    """Flag names with `_` written as `-`, as the engines' argument parsers accept both."""
    out = []
    for t in toks:
        if t.startswith("--"):
            name, eq, value = t.partition("=")
            t = name.replace("_", "-") + eq + value
        out.append(t)
    return out


def switch_state(toks, flag, default):
    """The state a boolean switch ends in: the last of `--x`, `--x=true`, `--no-x` or `--x=false` wins."""
    neg = "--no-" + flag[2:]
    state = default
    for t in toks:
        name, eq, value = t.partition("=")
        if name == flag:
            state = (value.lower() not in FALSE_WORDS) if eq else True
        elif name == neg:
            state = (value.lower() in FALSE_WORDS) if eq else False
    return state


def is_pooling(toks):
    if _has_flag(toks, POOLING_FLAGS):
        return True
    return any(v in values for flag, values in POOLING_VALUES.items() for v in flag_values(toks, flag))


def _multi_values(toks, flag):
    """Values of a flag that takes one or more arguments, up to the next flag."""
    out = []
    for i, t in enumerate(toks):
        if t == flag:
            for v in toks[i + 1:]:
                if v.startswith("--"):
                    break
                out.append(v)
        elif t.startswith(flag + "="):
            out.append(t[len(flag) + 1:])
    return out


def _lora_name(value):
    value = value.strip()
    if value.startswith("{"):
        try:
            return str(json.loads(value).get("name") or "") or None
        except (ValueError, AttributeError):
            m = re.search(r'name"?\s*:\s*"?([^",}]+)', value)
            return m.group(1).strip() if m else None
    return value.partition("=")[0] if "=" in value else value


def served_names(kind, toks):
    """(base names, LoRA names) an engine answers to."""
    names = _multi_values(toks, "--served-model-name")
    if not names:
        if kind == "sglang":
            names = flag_values(toks, "--model-path")[:1]
        else:
            names = flag_values(toks, "--model")[:1]
            if not names:
                rest = toks[toks.index("serve") + 1:] if "serve" in toks else toks
                names = [t for t in rest[:1] if not t.startswith("-")]
    loras = [_lora_name(v) for flag in ("--lora-modules", "--lora-paths") for v in _multi_values(toks, flag)]
    return names, [n for n in loras if n]


def gpu_set(svc):
    """Physical GPU ids an engine runs on, or None when it takes every GPU or the ids are not literal."""
    ids = []
    for d in (((svc.get("deploy") or {}).get("resources") or {}).get("reservations") or {}).get("devices") or []:
        ids += [str(i) for i in as_list(d.get("device_ids"))]
    if not ids:
        # Every GPU is mapped in, so a literal visible-devices list names physical GPUs.
        env = env_of(svc)
        for key in ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            if re.fullmatch(r"\d+(,\d+)*", env.get(key) or ""):
                return set(env[key].split(","))
        return None
    visible = env_of(svc).get("CUDA_VISIBLE_DEVICES")
    if visible and re.fullmatch(r"\d+(,\d+)*", visible):
        picked = [ids[int(i)] for i in visible.split(",") if int(i) < len(ids)]
        return set(picked) or None
    return set(ids)


def check_engines(path, services, out):
    engines = {n: s for n, s in services.items() if is_serving_engine(n, s)}
    info = {}
    for name, svc in engines.items():
        toks = norm_flags(service_tokens(svc))
        kind = engine_kind(name, dict(svc, image=engine_image(svc)))
        info[name] = (kind, toks, served_names(kind, toks))
        env = env_of(svc)
        for skind, flag, default, want, rule, suffix, msg in SERVING_SWITCHES:
            if skind != kind or (rule == "stack.engine-cache-report" and is_pooling(toks)):
                continue
            if switch_state(toks, flag, default) != want:
                out.append(Finding(path, 0, rule, f"{path}: services.{name} {msg}", key=f"{name}:{suffix}"))
        if kind == "vllm" and env.get("VLLM_USE_V2_MODEL_RUNNER") != "0" and env.get("VLLM_NEAR_DISABLE_UVA") != "1":
            out.append(Finding(path, 0, "stack.engine-uva",
                               f"{path}: services.{name} must set VLLM_NEAR_DISABLE_UVA=1", key=f"{name}:uva"))
    # A vLLM engine that shares a GPU with another model sizes its KV cache from free memory at start,
    # which depends on what the other model holds; it must give the size explicitly.
    gpus = {n: gpu_set(s) for n, s in engines.items()}
    # A GPU set that is not literal (every GPU, or chosen at deploy time) may overlap any other.
    def overlap(a, b):
        return gpus[a] is None or gpus[b] is None or bool(gpus[a] & gpus[b])

    for name, (kind, toks, (names, _)) in info.items():
        if kind != "vllm" or flag_values(toks, "--kv-cache-memory-bytes"):
            continue
        others = [o for o, (_, _, (onames, _)) in info.items()
                  if o != name and overlap(o, name) and set(onames) != set(names)]
        if others:
            out.append(Finding(path, 0, "stack.engine-shared-kv",
                               f"{path}: services.{name} shares a GPU with {', '.join(sorted(others))} "
                               f"and must set --kv-cache-memory-bytes", key=f"{name}:shared-kv"))
    return info


def check_proxy_serving(path, services, info, out, model=None):
    """Usage reaches cloud-api under a name an engine serves, and every LoRA name has a proxy."""
    proxied, has_proxy = set(), False
    for name, svc in services.items():
        if not (PROXY_IMAGE.match(image_of(svc)) or ("MODEL_NAME" in env_of(svc) and "CLOUD_API_URL" in env_of(svc))):
            continue
        has_proxy = True
        env = env_of(svc)
        missing = [v for v in ("CLOUD_API_URL",) if not env.get(v)]
        if env.get("CLOUD_API_USAGE_TOKEN") != USAGE_TOKEN_ENV:
            missing.append("CLOUD_API_USAGE_TOKEN")
        if missing:
            out.append(Finding(path, 0, "stack.proxy-usage",
                               f"{path}: services.{name}.environment must set {', '.join(missing)} for usage reports",
                               key=f"{name}:usage"))
        nofile = (svc.get("ulimits") or {}).get("nofile")
        limits = [nofile.get("soft"), nofile.get("hard")] if isinstance(nofile, dict) else [nofile]
        if not all(isinstance(v, int) and v >= MIN_PROXY_NOFILE for v in limits):
            out.append(Finding(path, 0, "stack.proxy-nofile",
                               f"{path}: services.{name}.ulimits.nofile must be at least {MIN_PROXY_NOFILE}",
                               key=f"{name}:nofile"))
        model_name = env.get("MODEL_NAME")
        if not model_name:
            out.append(Finding(path, 0, "stack.proxy-model",
                               f"{path}: services.{name}.environment must set MODEL_NAME for usage reports",
                               key=f"{name}:model-name"))
            continue
        proxied.add(model_name)
        names = set()
        for b in _proxy_backends_of(svc, services):
            names |= _engine_names(b, services, info, model)
        if names and model_name not in names:
            out.append(Finding(path, 0, "stack.proxy-model",
                               f"{path}: services.{name} MODEL_NAME is not a served or LoRA name of its engines",
                               key=f"{name}:model"))
    for name, (_, _, (_, loras)) in info.items():
        for lora in loras:
            if has_proxy and lora not in proxied:
                out.append(Finding(path, 0, "stack.proxy-model",
                                   f"{path}: services.{name} serves a LoRA name that no proxy reports usage for",
                                   key=f"{name}:{lora}"))


def _engine_names(b, services, info, model=None, seen=()):
    """Served and LoRA names behind a backend: an engine's own, or those of the engines a router or nginx
    sends to."""
    bsvc = services[b]
    if NGINX_IMAGE.match(image_of(bsvc)):
        return {n for t in _nginx_targets(bsvc, services, model) if t != b and t not in seen
                for n in _engine_names(t, services, info, model, seen + (b,))}
    if not engine_image(bsvc):
        return set()
    if b in info:
        return {n for group in info[b][2] for n in group}
    toks = norm_flags(service_tokens(bsvc))
    if "--served-model-name" in toks:
        return {n for group in served_names(engine_kind(b, dict(bsvc, image=engine_image(bsvc))), toks) for n in group}
    names = set()
    for t in _router_targets(bsvc, services):
        if t != b and t not in seen:
            names |= _engine_names(t, services, info, model, seen + (b,))
    return names


def _nginx_targets(svc, services, model):
    """Services an nginx sends to: literal and per-request proxy_pass hosts and upstream servers, read from
    its command, environment and the top-level configs it mounts."""
    texts = [" ".join(service_tokens(svc))] + [_s(v) for v in env_of(svc).values()]
    top = (model or {}).get("configs") or {}
    for c in as_list(svc.get("configs")):
        src = c.get("source") if isinstance(c, dict) else c
        if isinstance(top.get(src), dict):
            texts.append(_s(top[src].get("content")))
    hosts = []
    for text in texts:
        text = NGINX_COMMENT.sub("", text)
        hosts += PROXY_PASS.findall(text) + variable_upstreams(text)
        for block in UPSTREAM_SERVER.findall(text):
            hosts += UPSTREAM_HOST.findall(block)
    return [s for s in dict.fromkeys(_service_of(h, services) for h in hosts) if s]


def _service_of(host, services):
    if host in services:
        return host
    return next((n for n, s in services.items() if _s(s.get("container_name")) == host), None)


def _router_targets(svc, services):
    """Services a router names as `host:port` or a URL in its command or environment."""
    words = service_tokens(svc) + [_s(v) for v in env_of(svc).values()]
    hosts = re.findall(r"(?:\w+://)?([A-Za-z0-9_.-]+):\d+", " ".join(words))
    return [s for s in dict.fromkeys(_service_of(h, services) for h in hosts) if s]


def _proxy_backends_of(svc, services):
    by_container = {_s(s.get("container_name")): n for n, s in services.items()}
    env = env_of(svc)
    out = []
    for key in BACKEND_ENV:
        value = re.sub(r"^\$\{[A-Za-z0-9_]+:-(.*)\}$", r"\1", (env.get(key) or "").strip(), flags=re.S)
        for raw in value.split(","):
            raw = raw.strip()
            m = BACKEND_URL.fullmatch(raw)
            host = m.group(1) if m else None
            backend = host if host in services else by_container.get(host)
            if backend:
                out.append(backend)
    return out


def check_config_variant(ctx, path, out):
    """An engine's config_variant label changes whenever its image, command or environment changes."""
    if ctx.base is None or not ctx.base.has(path):
        return
    head, base = ctx.rendered(path), ctx.rendered_base(path)
    if head is None or base is None:
        return
    for name, svc in (head.get("services") or {}).items():
        old = (base.get("services") or {}).get(name)
        if old is None or not is_serving_engine(name, svc):
            continue
        new_label, old_label = _label(svc, CONFIG_VARIANT), _label(old, CONFIG_VARIANT)
        if old_label and not new_label:
            out.append(Finding(path, 0, "stack.config-variant",
                               f"{path}: services.{name} removes {CONFIG_VARIANT}", key=name))
            continue
        if not new_label:
            continue
        changed = [k for k in ("image", "entrypoint", "command", "environment") if svc.get(k) != old.get(k)]
        if changed and old_label == new_label:
            out.append(Finding(path, 0, "stack.config-variant",
                               f"{path}: services.{name} changed {', '.join(changed)} but kept {CONFIG_VARIANT}",
                               key=name))


def _label(svc, key):
    labels = svc.get("labels") or {}
    if isinstance(labels, list):
        labels = dict(_s(x).partition("=")[::2] for x in labels)
    return _s(labels.get(key)) if isinstance(labels, dict) else ""


def otel_scope(services):
    """Files that run a stack whose logs and metrics we collect: a collector, an engine or a proxy."""
    return any(n == "otelcol-contrib" or is_proxy_name(n) or ENGINE_IMAGE.match(image_of(s))
               or PROXY_IMAGE.match(image_of(s)) for n, s in services.items())


# ---------------------------------------------------------------- guard

def check(ctx):
    out = []
    isolated = set(ctx.services_allow.get("isolated_files", []))
    deployables = ctx.head.deployables()
    for path in sorted(isolated - set(deployables)):
        out.append(Finding(path, 0, "stack.engine-network", f"{path}: listed in isolated_files but missing",
                           key=path))
    for path in deployables:
        model = ctx.raw(path)
        if model is None:
            continue
        services = model.get("services") or {}
        if path in isolated:
            pending = {e.get("service") for e in ctx.services_allow.get("services", [])
                       if e.get("file") == path and e.get("isolation") == "pending"}
            check_isolation(path, model, pending, out)
        check_proxy_depends(path, model, services, out)
        check_proxy_env(path, services, out)
        check_registrar(path, model, services, out)
        check_dcgm_csv(path, model, services, out)
        check_node_exporter(path, services, out)
        if path.startswith("prod/"):
            check_proxy_serving(path, services, check_engines(path, services, out), out, model)
            check_config_variant(ctx, path, out)
        if otel_scope(services):
            # A collector config of an unexpected shape is a finding, never a crash.
            try:
                check_otel_collector(path, model, services, out)
                tags = check_otel_logs(path, services, out)
                check_otel_scrape(path, model, services, tags, out)
            except (AttributeError, KeyError, TypeError, ValueError):
                out.append(Finding(path, 0, "stack.otel-collector", f"{path}: collector config has an unexpected shape",
                                   key="shape"))
    return out


# ---------------------------------------------------------------- self-test fixtures

ENGINE_IMG = "lmsysorg/sglang@sha256:" + "0" * 64
PROXY_IMG = "nearaidev/vllm-proxy-rs@sha256:" + "0" * 64
COLLECTOR_IMG = "otel/opentelemetry-collector-contrib@sha256:" + "0" * 64
SCRAPE_CFG = """receivers:
  otlp:
    protocols:
      grpc:
        endpoint: 127.0.0.1:4317
  prometheus/apps:
    config:
      scrape_configs:
        - job_name: e
          metrics_path: /metrics
          static_configs:
            - targets: ['e:8000']
              labels:
                service: "sglang"
                source: "sglang"
                container_name: "e"
                model: "m"
                deployment: "d"
                env: "prod"
                host: "h"
                host_machine: "h"
                cvm_name: "c"
                ip: "ci-ip"
                port: "8000"
exporters:
  otlphttp/gateway:
    endpoint: ci-gateway
    sending_queue:
      num_consumers: 1
"""
LOG_E = '[{"source":"sglang","service":"sglang","tags":["model:m","deployment:d","env:prod","host:h","ip:ci-ip"]}]'
PROXY_ENV = ["VLLM_BASE_URL=http://e:8000", "MODEL_NAME=m", "CLOUD_API_URL=u",
             "WEB_CONTEXT_SEARCH_URL=https://api.search.brave.com/res/v1/llm/context",
             "WEB_CONTEXT_SEARCH_API_KEY=${WEB_CONTEXT_SEARCH_API_KEY}",
             "VLLM_PROXY_INLINE_MEDIA=${VLLM_PROXY_INLINE_MEDIA:-1}",
             "VLLM_PROXY_REJECTED_CONTENT_PART_TYPES=${VLLM_PROXY_REJECTED_CONTENT_PART_TYPES:-video_url}",
             "CLOUD_API_USAGE_TOKEN=${CLOUD_API_USAGE_TOKEN}"]
NOFILE = {"nofile": {"soft": 65535, "hard": 65535}}
GOOD = {
    "networks": {"eng": {"internal": True}},
    "volumes": {"otelcol_app_storage": {}},
    "configs": {
        "otelcol_app_config": {"content": SCRAPE_CFG},
        "registrar_script": {"content": 'INFERENCE_TOKEN="$${PROXY_TOKEN}"\ncurl -s -H "Authorization: Bearer '
                                        '$$INFERENCE_TOKEN" http://x/v1/models\n'},
    },
    "services": {
        "e": {"image": ENGINE_IMG, "networks": ["eng"], "environment": ["HF_HUB_OFFLINE=1"],
              "command": ["sglang", "serve", "--model-path", "m", "--enable-cache-report", "--enable-metrics"],
              "labels": {"com.datadoghq.ad.logs": LOG_E, "nearai.otel.scrape": "true",
                         "nearai.otel.service": "sglang", "nearai.otel.source": "sglang",
                         "nearai.otel.container_name": "e", "nearai.otel.model": "m",
                         "nearai.otel.deployment": "d", "nearai.otel.env": "prod", "nearai.otel.host": "h",
                         "nearai.otel.host_machine": "h", "nearai.otel.cvm_name": "c",
                         "nearai.otel.ip": "ci-ip", "nearai.otel.port": "8000", "nearai.otel.path": "/metrics"}},
        "proxy-x": {"image": PROXY_IMG, "networks": ["default", "eng"], "environment": PROXY_ENV, "ulimits": NOFILE},
        "otelcol-contrib": {"image": COLLECTOR_IMG, "networks": ["default"],
                            "environment": ["MONITORING_INGEST_TOKEN=${MONITORING_INGEST_TOKEN:-}",
                                            "CVM_NAME=${CVM_NAME:-unknown}", "CVM_HOST=${CVM_HOST:-unknown}",
                                            "DD_HOSTNAME=${DD_HOSTNAME:-unknown}", "ENV=${ENV:-unknown}",
                                            "HOST_IP=${HOST_IP:-unknown}"],
                            "configs": [{"source": "otelcol_app_config"}],
                            "labels": {"com.datadoghq.ad.logs": '[{"source":"otelcol-contrib",'
                                       '"service":"otelcol-contrib","tags":["deployment:d","env:prod",'
                                       '"host:h","ip:ci-ip"]}]'}},
        "model-proxy-registrar": {"image": "curlimages/curl@sha256:" + "0" * 64, "networks": ["default"],
                                  "configs": [{"source": "registrar_script"}],
                                  "environment": ["PROXY_TOKEN=${PROXY_TOKEN}"]},
    },
}
P = "prod/a.yaml"
FILES = {P: "services: {}\n", SERVICES: json.dumps({"services": [], "env": [], "isolated_files": [P]})}


def _mut(*steps):
    """A copy of GOOD with each (path, value) step applied; a step whose value is None deletes the key."""
    m = copy.deepcopy(GOOD)
    for path, value in steps:
        node = m
        for k in path[:-1]:
            node = node[k]
        if value is None:
            del node[path[-1]]
        else:
            node[path[-1]] = copy.deepcopy(value)
    return m


def _case(name, rule, model, files=FILES):
    return (name, rule, files, None, None, None, {"raw": {P: model}})


OTEL_CFG = SCRAPE_CFG
NGINX = {"image": "nginx@sha256:" + "0" * 64, "networks": ["default"], "configs": [{"source": "nginx_conf"}]}
PER_REQUEST_CONF = ("server {\n  listen 9000;\n  location / {\n    set $$u http://proxy-x:8000;\n"
                    "    proxy_pass $$u;\n  }\n}\n")
PENDING = dict(FILES, **{SERVICES: json.dumps({"isolated_files": [P], "services": [
    {"file": P, "service": "e", "isolation": "pending"}]})})
PENDING_GONE = dict(FILES, **{SERVICES: json.dumps({"isolated_files": [P], "services": [
    {"file": P, "service": "gone", "isolation": "pending"}]})})
NOT_ISOLATED = dict(FILES, **{SERVICES: json.dumps({"isolated_files": [], "services": [], "env": []})})
HOLDER = {"image": "curlimages/curl@sha256:" + "0" * 64, "networks": {"eng": {"aliases": ["e"]}}}
SHARED = ((("services", "e", "networks"), None), (("services", "e", "network_mode"), "service:sidecar-n"),
          (("services", "sidecar-n"), HOLDER))
DCGM = {"image": "nvcr.io/nvidia/k8s/dcgm-exporter@sha256:" + "0" * 64, "networks": ["default"],
        "configs": [{"source": "dcgm_csv"}]}
NODE_EXPORTER = {"image": "prom/node-exporter@sha256:" + "0" * 64, "networks": ["default"],
                 "command": ["--collector.disable-defaults", "--collector.cpu", "--collector.vmstat",
                             "--collector.vmstat.fields=^(oom_kill)$$"]}
VLLM_IMG = "nearaidev/vllm@sha256:" + "0" * 64
VLLM_CMD = ["m", "--served-model-name", "m", "--enable-prompt-tokens-details",
            "--lora-modules", '{"name":"m-lora","path":"/a"}']
SG_CMD = ["sglang", "serve", "--model-path", "/w", "--served-model-name", "m", "--enable-cache-report",
          "--enable-metrics", "--lora-paths", "m-lora=/a"]
VLLM_ENGINE = {"image": VLLM_IMG, "networks": ["eng"], "command": VLLM_CMD,
               "environment": ["HF_HUB_OFFLINE=1", "VLLM_NEAR_DISABLE_UVA=1"],
               "deploy": {"resources": {"reservations": {"devices": [{"driver": "nvidia", "device_ids": ["0"],
                                                                      "capabilities": ["gpu"]}]}}}}
SG_ENGINE = dict(VLLM_ENGINE, image=ENGINE_IMG, command=SG_CMD, environment=["HF_HUB_OFFLINE=1"])
LORA_PROXY = {"image": PROXY_IMG, "networks": ["default", "eng"], "ulimits": NOFILE,
              "environment": [v.replace("MODEL_NAME=m", "MODEL_NAME=m-lora") for v in PROXY_ENV]}


def _serving(*steps, engine=VLLM_ENGINE, proxy_env=None, extra=None):
    """GOOD with proxy-x sending to one serving engine, model-x, and a proxy for its LoRA name."""
    env = [v.replace("http://e:8000", "http://model-x:8000") for v in (proxy_env or PROXY_ENV)]
    lora = dict(LORA_PROXY, environment=[v.replace("http://e:8000", "http://model-x:8000")
                                         for v in LORA_PROXY["environment"]])
    base = [(("services", "model-x"), engine), (("services", "proxy-x", "environment"), env),
            (("services", "proxy-lora"), lora)]
    return _mut(*base, *(extra or ()), *steps)


def _via_nginx(conf):
    """Steps that add an nginx service `ngx` with `conf` mounted from a top-level config."""
    return ((("configs", "ngx_conf"), {"content": conf}),
            (("services", "ngx"), dict(NGINX, networks=["default", "eng"], configs=[{"source": "ngx_conf"}])))


def _cmd(cmd, drop=(), add=()):
    return [t for t in cmd if t not in drop] + list(add)


OTHER_GPU = {"resources": {"reservations": {"devices": [{"driver": "nvidia", "device_ids": ["1"],
                                                           "capabilities": ["gpu"]}]}}}
CV_LABELS = {CONFIG_VARIANT: "r1"}
CV_BASE = {P: {"services": {"model-x": dict(VLLM_ENGINE, labels=CV_LABELS)}}}
SERVING_FILES = NOT_ISOLATED
CASES = [
    ("compliant model", None, FILES, None, None, None, {"raw": {P: GOOD}}),
    ("engine in a sidecar's network namespace", None, FILES, None, None, None, {"raw": {P: _mut(*SHARED)}}),
    _case("engine on the host network", "stack.engine-network",
          _mut((("services", "e", "networks"), None), (("services", "e", "network_mode"), "host"))),
    _case("engine joins a namespace that is not a sidecar's", "stack.engine-network",
          _mut((("services", "e", "networks"), None), (("services", "e", "network_mode"), "service:helper"),
               (("services", "helper"), HOLDER))),
    _case("namespace sidecar on a routable network", "stack.engine-network",
          _mut(*SHARED, (("networks", "eng", "internal"), False))),
    _case("namespace sidecar without the engine's alias", "stack.engine-network",
          _mut(*SHARED, (("services", "sidecar-n", "networks"), ["eng"]))),
    _case("namespace sidecar publishes a port", "stack.engine-network",
          _mut(*SHARED, (("services", "sidecar-n", "ports"), ["9000:9000"]))),
    _case("engine network declared external", "stack.engine-network",
          _mut((("networks", "eng", "external"), True))),
    _case("engine in a namespace also lists networks", "stack.engine-network",
          _mut(*SHARED, (("services", "e", "networks"), ["eng"]))),
    _case("namespace sidecar alias names no engine", "stack.engine-network",
          _mut(*SHARED, (("services", "sidecar-n", "networks", "eng", "aliases"), ["e", "other"]))),
    _case("namespace sidecar is privileged", "stack.engine-network",
          _mut(*SHARED, (("services", "sidecar-n", "privileged"), True))),
    _case("namespace sidecar runs a collector image", "stack.engine-network",
          _mut(*SHARED, (("services", "sidecar-n", "image"), COLLECTOR_IMG))),
    _case("namespace sidecar lists no networks", "stack.engine-network",
          _mut(*SHARED, (("services", "sidecar-n", "networks"), None))),
    _case("non-engine joins an engine's namespace", "stack.engine-member",
          _mut((("services", "x"), {"image": "nginx@sha256:" + "0" * 64, "network_mode": "service:e"}))),
    _case("non-engine joins a sidecar by container name", "stack.engine-member",
          _mut(*SHARED, (("services", "sidecar-n", "container_name"), "holder-c"),
               (("services", "x"), {"image": "nginx@sha256:" + "0" * 64, "network_mode": "container:holder-c"}))),
    _case("non-engine joins a proxy's namespace", "stack.engine-member",
          _mut((("services", "x"), {"image": "nginx@sha256:" + "0" * 64, "network_mode": "service:proxy-x"}))),
    _case("proxy joins an engine network namespace", "stack.engine-member",
          _mut(*SHARED, (("services", "proxy-x", "networks"), None),
               (("services", "proxy-x", "network_mode"), "service:sidecar-n"))),
    ("engine outside isolated_files is not checked", None, NOT_ISOLATED, None, None, None,
     {"raw": {P: _mut((("networks", "eng", "internal"), False))}}),
    _case("engine network not internal", "stack.engine-network",
          _mut((("networks", "eng", "internal"), False))),
    _case("engine publishes a port", "stack.engine-network",
          _mut((("services", "e", "ports"), ["8000:8000"]))),
    _case("engine reads HF_HUB_OFFLINE from a variable", "stack.engine-network",
          _mut((("services", "e", "environment"), ["HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}"]))),
    _case("non-engine on an engine network", "stack.engine-member",
          _mut((("services", "x"), {"image": "nginx@sha256:" + "0" * 64, "networks": ["eng"]}))),
    _case("collector OTLP receiver not on loopback", "stack.engine-member",
          _mut((("services", "c"), {"image": COLLECTOR_IMG, "networks": ["eng"], "configs": [{"source": "col"}]}),
               (("configs", "col"), {"content": "receivers:\n  otlp:\n    protocols:\n      grpc:\n"
                                                "        endpoint: 0.0.0.0:4317\n"}))),
    _case("proxy backend names no service", "stack.engine-backend",
          _mut((("services", "proxy-x", "environment"),
                [v.replace("http://e:8000", "http://nowhere:8000") for v in PROXY_ENV]))),
    _case("backend value is never printed", "stack.engine-backend",
          _mut((("services", "proxy-x", "environment"),
                [v.replace("http://e:8000", "http://" + SENTINEL + ":8000") for v in PROXY_ENV]))),
    ("pending engine follows the contract", "stack.engine-pending", PENDING, None, None, None,
     {"raw": {P: GOOD}}),
    ("pending service is not in the file", "stack.engine-pending", PENDING_GONE, None, None, None,
     {"raw": {P: GOOD}}),
    _case("proxy depends on a model", "stack.proxy-depends",
          _mut((("services", "proxy-x", "depends_on"), {"model-x": {"condition": "service_started"}}))),
    _case("proxy env without the search key", "stack.proxy-env",
          _mut((("services", "proxy-x", "environment"),
                [v for v in PROXY_ENV if "WEB_CONTEXT_SEARCH_API_KEY" not in v]))),
    _case("proxy env with interpolated search url", None,
          _mut((("services", "proxy-x", "environment"),
                [v.replace("https://api.search.brave.com/res/v1/llm/context", "${WEB_CONTEXT_SEARCH_URL}")
                 for v in PROXY_ENV]))),
    _case("proxy env with unlisted search url", "stack.proxy-env",
          _mut((("services", "proxy-x", "environment"),
                [v.replace("https://api.search.brave.com/res/v1/llm/context", "https://example.com/search")
                 for v in PROXY_ENV]))),
    _case("registrar probe without the bearer header", "stack.registrar-auth",
          _mut((("configs", "registrar_script"),
                {"content": 'INFERENCE_TOKEN="$${PROXY_TOKEN}"\ncurl -s http://x/v1/models\n'}))),
    _case("collector marker missing for one variable", "stack.otel-collector",
          _mut((("services", "otelcol-contrib", "environment"),
                ["MONITORING_INGEST_TOKEN=${MONITORING_INGEST_TOKEN:-}", "CVM_NAME=c",
                 "CVM_HOST=${CVM_HOST:-unknown}", "DD_HOSTNAME=${DD_HOSTNAME:-unknown}",
                 "ENV=${ENV:-unknown}", "HOST_IP=${HOST_IP:-unknown}"]))),
    _case("gateway with two consumers", "stack.otel-collector",
          _mut((("configs", "otelcol_app_config", "content"),
                OTEL_CFG.replace("num_consumers: 1", "num_consumers: 2")))),
    _case("log label is not JSON", "stack.otel-logs",
          _mut((("services", "e", "labels", "com.datadoghq.ad.logs"), "[not json"))),
    _case("nginx does not depend on a per-request upstream", "stack.proxy-depends",
          _mut((("configs", "nginx_conf"), {"content": PER_REQUEST_CONF}), (("services", "nginx"), NGINX),
               (("configs", "otelcol_app_config", "content"), SCRAPE_CFG.replace('port: "8000"', 'port: "9000"')))),
    _case("nginx depends on its per-request upstream", None,
          _mut((("configs", "nginx_conf"), {"content": PER_REQUEST_CONF}),
               (("services", "nginx"), dict(NGINX, depends_on={"proxy-x": {"condition": "service_started"}})),
               (("configs", "otelcol_app_config", "content"), SCRAPE_CFG.replace('port: "8000"', 'port: "9000"')))),
    _case("scrape port differs from a per-request public port", "stack.otel-scrape",
          _mut((("configs", "nginx_conf"), {"content": PER_REQUEST_CONF}),
               (("services", "nginx"), dict(NGINX, depends_on={"proxy-x": {"condition": "service_started"}})))),
    _case("scrape label differs from the target", "stack.otel-scrape",
          _mut((("configs", "otelcol_app_config", "content"),
                OTEL_CFG.replace('host: "h"', 'host: "other"')))),
    _case("DCGM csv with three fields", None,
          _mut((("configs", "dcgm_csv"), {"content": "DCGM_FI_DEV_GPU_TEMP, gauge, GPU temperature (in C).\n"}),
               (("services", "dcgm"), DCGM))),
    _case("DCGM csv help text with a comma", "stack.dcgm-csv",
          _mut((("configs", "dcgm_csv"), {"content": "DCGM_FI_DEV_GPU_TEMP, gauge, GPU temperature, in C.\n"}),
               (("services", "dcgm"), DCGM))),
    _case("DCGM csv with comment and blank lines", None,
          _mut((("configs", "dcgm_csv"), {"content": "# counters\n\nDCGM_FI_DEV_GPU_TEMP, gauge, GPU temperature.\n"}),
               (("services", "dcgm"), DCGM))),
    _case("DCGM csv line with too few fields", "stack.dcgm-csv",
          _mut((("configs", "dcgm_csv"), {"content": "DCGM_FI_DEV_GPU_TEMP, gauge\n"}),
               (("services", "dcgm"), DCGM))),
    _case("DCGM config from a file", "stack.dcgm-csv",
          _mut((("configs", "dcgm_csv"), {"file": "./dcgm.csv"}),
               (("services", "dcgm"), DCGM))),
    _case("DCGM csv line without a field name", "stack.dcgm-csv",
          _mut((("configs", "dcgm_csv"), {"content": "GPU_TEMP, gauge, GPU temperature.\n"}),
               (("services", "dcgm"), DCGM))),
    _case("node-exporter with the reviewed collectors", None,
          _mut((("services", "node-exporter"), NODE_EXPORTER))),
    _case("node-exporter with another collector", "stack.node-exporter",
          _mut((("services", "node-exporter"), dict(NODE_EXPORTER, command=NODE_EXPORTER["command"]
                                                    + ["--collector.systemd"])))),
    _case("node-exporter with defaults disabled by value", None,
          _mut((("services", "node-exporter"),
                dict(NODE_EXPORTER, command=["--collector.disable-defaults=true"] + NODE_EXPORTER["command"][1:])))),
    _case("node-exporter with defaults disabled set to false", "stack.node-exporter",
          _mut((("services", "node-exporter"),
                dict(NODE_EXPORTER, command=["--collector.disable-defaults=false"] + NODE_EXPORTER["command"][1:])))),
    _case("node-exporter with a collector turned off", None,
          _mut((("services", "node-exporter"), dict(NODE_EXPORTER, command=NODE_EXPORTER["command"]
                                                    + ["--no-collector.hwmon"])))),
    _case("node-exporter string command with an extra collector", "stack.node-exporter",
          _mut((("services", "node-exporter"),
                dict(NODE_EXPORTER, command="--collector.disable-defaults --collector.cpu --collector.systemd")))),
    _case("node-exporter with its defaults on", "stack.node-exporter",
          _mut((("services", "node-exporter"), dict(NODE_EXPORTER, command=["--collector.cpu"])))),
    _case("node-exporter entrypoint with an extra collector", "stack.node-exporter",
          _mut((("services", "node-exporter"),
                dict(NODE_EXPORTER, entrypoint=["/bin/node_exporter", "--collector.systemd"])))),
    _case("node-exporter shell entrypoint with an extra collector", "stack.node-exporter",
          _mut((("services", "node-exporter"),
                dict(NODE_EXPORTER, entrypoint=["/bin/sh", "-c", "exec /bin/node_exporter --collector.systemd \"$$@\"", "--"])))),
    _case("vLLM engine with the serving flags", None, _serving(), SERVING_FILES),
    _case("SGLang engine with the serving flags", None,
          _serving(engine=SG_ENGINE), SERVING_FILES),
    _case("pooling engine without a cache report", None,
          _serving(engine=dict(VLLM_ENGINE, command=_cmd(VLLM_CMD, ["--enable-prompt-tokens-details"], ["--runner", "pooling"]))),
          SERVING_FILES),
    _case("vLLM engine without the cached-token flag", "stack.engine-cache-report",
          _serving(engine=dict(VLLM_ENGINE, command=_cmd(VLLM_CMD, ["--enable-prompt-tokens-details"]))), SERVING_FILES),
    _case("SGLang engine without the cache report", "stack.engine-cache-report",
          _serving(engine=dict(SG_ENGINE, command=_cmd(SG_CMD, ["--enable-cache-report"]))), SERVING_FILES),
    _case("vLLM engine turns the cached-token flag back off", "stack.engine-cache-report",
          _serving(engine=dict(VLLM_ENGINE, command=_cmd(VLLM_CMD, add=["--no-enable-prompt-tokens-details"]))),
          SERVING_FILES),
    _case("vLLM engine spells the cached-token flag with underscores", None,
          _serving(engine=dict(VLLM_ENGINE, command=["--" + t[2:].replace("-", "_") if t.startswith("--enable") else t
                                                     for t in VLLM_CMD])), SERVING_FILES),
    _case("vLLM engine turns the prefix cache off with underscores", "stack.engine-prefix-cache",
          _serving(engine=dict(VLLM_ENGINE, command=_cmd(VLLM_CMD, add=["--no_enable_prefix_caching"]))), SERVING_FILES),
    _case("vLLM engine turns the prefix cache off after turning it on", "stack.engine-prefix-cache",
          _serving(engine=dict(VLLM_ENGINE, command=_cmd(VLLM_CMD, add=["--enable-prefix-caching",
                                                                      "--enable-prefix-caching=false"]))),
          SERVING_FILES),
    _case("vLLM engine turns the prefix cache on explicitly", None,
          _serving(engine=dict(VLLM_ENGINE, command=_cmd(VLLM_CMD, add=["--enable-prefix-caching"]))), SERVING_FILES),
    _case("vLLM engine turns the prefix cache off", "stack.engine-prefix-cache",
          _serving(engine=dict(VLLM_ENGINE, command=_cmd(VLLM_CMD, add=["--no-enable-prefix-caching"]))), SERVING_FILES),
    _case("SGLang engine turns the radix cache off", "stack.engine-prefix-cache",
          _serving(engine=dict(SG_ENGINE, command=_cmd(SG_CMD, add=["--disable-radix-cache"]))), SERVING_FILES),
    _case("SGLang engine without metrics", "stack.engine-metrics",
          _serving(engine=dict(SG_ENGINE, command=_cmd(SG_CMD, ["--enable-metrics"]))), SERVING_FILES),
    _case("vLLM engine without the UVA setting", "stack.engine-uva",
          _serving(engine=dict(VLLM_ENGINE, environment=["HF_HUB_OFFLINE=1"])), SERVING_FILES),
    _case("vLLM engine on the V1 runner without the UVA setting", None,
          _serving(engine=dict(VLLM_ENGINE, environment=["HF_HUB_OFFLINE=1", "VLLM_USE_V2_MODEL_RUNNER=0"])), SERVING_FILES),
    _case("vLLM engine shares a GPU with another model", "stack.engine-shared-kv",
          _serving(extra=[(("services", "model-y"), dict(SG_ENGINE, command=SG_CMD[:5] + ["n"] + SG_CMD[6:]))]),
          SERVING_FILES),
    _case("vLLM engine shares a GPU with another model and sets its KV size", None,
          _serving(engine=dict(VLLM_ENGINE, command=VLLM_CMD + ["--kv-cache-memory-bytes", "8589934592"]),
                   extra=[(("services", "model-y"), dict(SG_ENGINE, command=SG_CMD[:5] + ["n"] + SG_CMD[6:]))]),
          SERVING_FILES),
    _case("engines of one model on the same GPU", None,
          _serving(extra=[(("services", "model-y"), SG_ENGINE)]), SERVING_FILES),
    _case("vLLM engine pinned to another GPU of the device list", None,
          _serving(engine=dict(VLLM_ENGINE, environment=["HF_HUB_OFFLINE=1", "VLLM_NEAR_DISABLE_UVA=1",
                                                  "CUDA_VISIBLE_DEVICES=1"],
                        deploy={"resources": {"reservations": {"devices": [
                            {"driver": "nvidia", "device_ids": ["0", "1"], "capabilities": ["gpu"]}]}}}),
                   extra=[(("services", "model-y"), dict(SG_ENGINE, command=SG_CMD[:5] + ["n"] + SG_CMD[6:]))]),
          SERVING_FILES),
    _case("vLLM engine on every GPU next to another model", "stack.engine-shared-kv",
          _serving(engine=dict(VLLM_ENGINE, deploy={"resources": {"reservations": {"devices": [{"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}]}}}),
                   extra=[(("services", "model-y"), dict(SG_ENGINE, command=SG_CMD[:5] + ["n"] + SG_CMD[6:]))]),
          SERVING_FILES),
    _case("vLLM engine on another GPU chosen by CUDA_VISIBLE_DEVICES", None,
          _serving(engine=dict(VLLM_ENGINE, deploy={"resources": {"reservations": {"devices": [
                                   {"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}]}}},
                               environment=["HF_HUB_OFFLINE=1", "VLLM_NEAR_DISABLE_UVA=1", "CUDA_VISIBLE_DEVICES=1"]),
                   extra=[(("services", "model-y"), dict(SG_ENGINE, command=SG_CMD[:5] + ["n"] + SG_CMD[6:]))]),
          SERVING_FILES),
    _case("vLLM engine on another GPU chosen by NVIDIA_VISIBLE_DEVICES", None,
          _serving(engine=dict(VLLM_ENGINE, deploy={"resources": {"reservations": {"devices": [{"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}]}}},
                               environment=["HF_HUB_OFFLINE=1", "VLLM_NEAR_DISABLE_UVA=1", "NVIDIA_VISIBLE_DEVICES=1"]),
                   extra=[(("services", "model-y"), dict(SG_ENGINE, command=SG_CMD[:5] + ["n"] + SG_CMD[6:]))]),
          SERVING_FILES),
    _case("proxy without the usage token", "stack.proxy-usage",
          _serving(proxy_env=[v for v in PROXY_ENV if not v.startswith("CLOUD_API_USAGE_TOKEN=")]), SERVING_FILES),
    _case("proxy with an empty cloud-api URL", "stack.proxy-usage",
          _serving(proxy_env=[v.replace("CLOUD_API_URL=u", "CLOUD_API_URL=") for v in PROXY_ENV]), SERVING_FILES),
    _case("proxy without an open-files limit", "stack.proxy-nofile",
          _serving((("services", "proxy-x", "ulimits"), None)), SERVING_FILES),
    _case("proxy with a low open-files limit", "stack.proxy-nofile",
          _serving((("services", "proxy-x", "ulimits"), {"nofile": 4096})), SERVING_FILES),
    _case("proxy model name not served", "stack.proxy-model",
          _serving(proxy_env=[v.replace("MODEL_NAME=m", "MODEL_NAME=other") for v in PROXY_ENV]), SERVING_FILES),
    _case("proxy model name not served, backends given as a defaulted list", "stack.proxy-model",
          _serving(proxy_env=[v.replace("VLLM_BASE_URL=http://e:8000", "VLLM_BACKEND_URLS=${B:-http://e:8000,http://e:8000}")
                              .replace("MODEL_NAME=m", "MODEL_NAME=other") for v in PROXY_ENV]), SERVING_FILES),
    _case("proxy without a model name", "stack.proxy-model",
          _serving(proxy_env=[v for v in PROXY_ENV if not v.startswith("MODEL_NAME=")]), SERVING_FILES),
    _case("router to the proxy's engine", None,
          _serving(extra=[(("services", "router"), {"image": VLLM_IMG, "networks": ["eng"],
                                                    "command": ["--decode", "model-x:8000"]})],
                   proxy_env=[v.replace("http://e:8000", "http://router:9200") for v in PROXY_ENV]), SERVING_FILES),
    _case("router to an engine that does not serve the proxy's model", "stack.proxy-model",
          _serving(extra=[(("services", "router"), {"image": VLLM_IMG, "networks": ["eng"],
                                                    "command": ["--decode", "model-x:8000"]}),
                          (("services", "model-y"), dict(SG_ENGINE, command=SG_CMD[:5] + ["n"] + SG_CMD[6:],
                                                         deploy=OTHER_GPU))],
                   proxy_env=[v.replace("http://e:8000", "http://router:9200").replace("MODEL_NAME=m", "MODEL_NAME=n")
                              for v in PROXY_ENV]), SERVING_FILES),
    _case("proxy through nginx to its engine", None,
          _serving(*_via_nginx("server {\n  listen 8080;\n  location / { proxy_pass http://model-x:8000; }\n}\n"),
                   proxy_env=[v.replace("http://e:8000", "http://ngx:8080") for v in PROXY_ENV]), SERVING_FILES),
    _case("proxy through nginx to an engine that does not serve its model", "stack.proxy-model",
          _serving(*_via_nginx("server {\n  listen 8080;\n  location / { proxy_pass http://model-x:8000; }\n}\n"),
                   proxy_env=[v.replace("http://e:8000", "http://ngx:8080").replace("MODEL_NAME=m", "MODEL_NAME=other")
                              for v in PROXY_ENV]), SERVING_FILES),
    _case("proxy through an nginx upstream to an engine that does not serve its model", "stack.proxy-model",
          _serving(*_via_nginx("upstream eng {\n  server model-x:8000;\n}\nserver {\n  listen 8080;\n"
                               "  location / { proxy_pass http://eng; }\n}\n"),
                   proxy_env=[v.replace("http://e:8000", "http://ngx:8080").replace("MODEL_NAME=m", "MODEL_NAME=other")
                              for v in PROXY_ENV]), SERVING_FILES),
    _case("LoRA name without a proxy", "stack.proxy-model",
          _serving((("services", "proxy-lora"), None)), SERVING_FILES),
    _case("engine outside the model- names without the cached-token flag", "stack.engine-cache-report",
          _serving(extra=[(("services", "engine-z"), dict(VLLM_ENGINE, deploy=OTHER_GPU, command=[
              "z", "--served-model-name", "z", "--kv-cache-memory-bytes", "8589934592"]))]), SERVING_FILES),
    _case("engine built inline from an engine image without the cached-token flag", "stack.engine-cache-report",
          _serving(extra=[(("services", "model-z"), dict(
              VLLM_ENGINE, image="local-z", build={"context": ".", "dockerfile_inline": "FROM " + VLLM_IMG + "\n"},
              deploy=OTHER_GPU, command=["z", "--kv-cache-memory-bytes", "8589934592"]))]), SERVING_FILES),
    _case("helper command on an engine image", None,
          _serving(extra=[(("services", "probe"), {"image": VLLM_IMG, "networks": ["eng"],
                                                   "command": ["python3", "-c", "print(1)"]})]), SERVING_FILES),
    _case("proxy to an engine outside the model- names", None,
          _serving(extra=[(("services", "engine-z"), dict(VLLM_ENGINE, deploy=OTHER_GPU, command=[
              "z", "--served-model-name", "z", "--enable-prompt-tokens-details",
              "--kv-cache-memory-bytes", "8589934592"]))],
                   proxy_env=[v.replace("http://e:8000", "http://engine-z:8000").replace("MODEL_NAME=m", "MODEL_NAME=z")
                              for v in PROXY_ENV]), SERVING_FILES),
    _case("proxy behind a router", None,
          _serving(extra=[(("services", "router"), {"image": VLLM_IMG, "networks": ["eng"],
                                                    "command": ["--prefill", "model-x:8100", "--decode", "model-x:8000"]})],
                   proxy_env=[v.replace("http://e:8000", "http://router:9200") for v in PROXY_ENV]), SERVING_FILES),
    ("engine changed with a new config_variant", None, SERVING_FILES, SERVING_FILES,
     {P: {"services": {"model-x": dict(VLLM_ENGINE, image=ENGINE_IMG, labels={CONFIG_VARIANT: "r2"})}}}, CV_BASE,
     {"raw": {P: GOOD}}),
    ("engine changed with the same config_variant", "stack.config-variant", SERVING_FILES, SERVING_FILES,
     {P: {"services": {"model-x": dict(VLLM_ENGINE, command=VLLM_CMD + ["--max-num-seqs", "8"], labels=CV_LABELS)}}},
     CV_BASE, {"raw": {P: GOOD}}),
    ("engine changed and config_variant removed", "stack.config-variant", SERVING_FILES, SERVING_FILES,
     {P: {"services": {"model-x": dict(VLLM_ENGINE, command=VLLM_CMD + ["--max-num-seqs", "8"])}}},
     CV_BASE, {"raw": {P: GOOD}}),
    ("router environment change keeps config_variant", None, SERVING_FILES, SERVING_FILES,
     {P: {"services": {"router": {"image": VLLM_IMG, "command": ["--decode", "e:8000"], "environment": ["B=2"],
                                  "labels": CV_LABELS}}}},
     {P: {"services": {"router": {"image": VLLM_IMG, "command": ["--decode", "e:8000"], "environment": ["B=1"],
                                  "labels": CV_LABELS}}}},
     {"raw": {P: GOOD}}),
    ("label-only change keeps config_variant", None, SERVING_FILES, SERVING_FILES,
     {P: {"services": {"model-x": dict(VLLM_ENGINE, labels=dict(CV_LABELS, other="x"))}}}, CV_BASE,
     {"raw": {P: GOOD}}),
]
