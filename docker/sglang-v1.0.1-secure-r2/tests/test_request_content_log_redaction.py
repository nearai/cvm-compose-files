"""CPU checks for the request-content-log-redaction and log-redaction-more-sites patches
on SGLang v1.0.1.

Runs outside the image (stdlib + `requests`):
    python3 test_request_content_log_redaction.py --root <.../python/sglang/srt>

* utils/log_redaction.py is loaded by path and exercised directly.
* multimodal/media_io.py open_remote_media / _redacted_request_exception are extracted with ast and
  run against a fake HTTP session that answers 404, times out, and fails to connect: the error text
  must keep inference-proxy's `NNN Client Error: ... for url: ` shape (src/proxy.rs
  message_is_client_fetch_4xx) while carrying only `<url len=N>`.
* Functions touched by log-redaction-more-sites are extracted with ast and run with a synthetic marker value.
* Static checks of the log format at the remaining sites.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import logging
import re
import secrets
import sys
import traceback
import types
import typing
from pathlib import Path

# Signature, credential and password values are generated per run.
SIG, CRED, PASSWORD = secrets.token_hex(8), secrets.token_hex(10), secrets.token_hex(8)
URL = f"https://cdn.example.com/users/u-8812734/uploads/IMG_holiday.png?X-Amz-Signature={SIG}&X-Amz-Credential={CRED}"
SECRET_BITS = ("u-8812734", "IMG_holiday", "X-Amz-Signature", SIG, CRED, "/users/",
               "cdn.example.com")
# Synthetic value used by the log-redaction-more-sites checks.
MARKER = "zq-marker-5521"
URL_SHAPE = re.compile(r"<url len=\d+>")
B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
DATA_URI = "data:image/png;base64," + B64

# Log calls that must describe a value by length or type only: file (under --root) -> expressions.
LOG_SITES = {
    'function_call/qwen25_detector.py': ['match_result'],
    'function_call/mistral_detector.py': ['json_array_str'],
    'function_call/internlm_detector.py': ['json.dumps(parameters, ensure_ascii=False)', 'list(tool_indices.keys())', 'name'],
    'function_call/inkling_detector.py': ['name', 'payload'],
    'function_call/mimo_detector.py': ['func_name', 'param_name', 'param_value'],
    'function_call/gigachat3_detector.py': ['cur_args[:50]', 'delta_args[:100]', 'func_name', 'new_text', 'prev_args[:50]', 'text'],
    'function_call/gigachat35_detector.py': ['name'],
    'function_call/gpt_oss_detector.py': ['content[:100]', 'function_name'],
    'function_call/kimik2_detector.py': ['function_call_tuples', 'function_name'],
    'function_call/apertus2509_detector.py': ['name'],
    'function_call/deepseekv32_detector.py': ['func_name'],
    'function_call/ernie55_detector.py': ['name'],
    'function_call/granite_toolcall_detector.py': ['func_name', 'name', 'raw'],
    'function_call/hunyuan_detector.py': ['function_name', 'tool_name'],
    'function_call/k2_v3_detector.py': ['name'],
    'function_call/lfm2_detector.py': ['function_name', 'keyword.arg'],
    'function_call/minicpm5_detector.py': ['func_name', 'key'],
    'function_call/minimax_m2.py': ['function_name'],
    'function_call/minimax_m3.py': ['func_name'],
    'function_call/muse_glimmer_detector.py': ['name'],
    'function_call/pythonic_detector.py': ['function_name'],
    'function_call/step3_detector.py': ['func_name'],
    'function_call/xing4_0_detector.py': ['tool_name'],
    'function_call/zyphra_xml_detector.py': ['name'],
    'parser/inkling_output.py': ['message'],
    'parser/deepseek_recipe_output.py': ['call.name'],
    'parser/response_template.py': ['name', 'value'],
    'sampling/sampling_params.py': ['token'],
    'managers/mm_schedule.py': ['cache_key'],
    'managers/req.py': ['stop_regex_str'],
    'managers/scheduler.py': ['recv_req.parameters'],
    'entrypoints/harmony_utils.py': ['tool.type'],
    'entrypoints/anthropic/serving.py': ["(raw_args or '')[:200]", "(tc_func.arguments or '')[:100]", 'data_str[:200]', 'e.detail', 'error_message', 'message', 'tool.name', 'tool.type', 'tool_call.function.name'],
    '../multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/cosmos3.py': ['prompt'],
    '../multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/cosmos3_simulation/dreams.py': ['prompt'],
    '../multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/cosmos3_simulation/transfer.py': ['prompt'],
    '../multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/wan_animate_2/audio.py': ['reference_video_path'],
    '../multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/hunyuan_image3/ar_stage.py': ['raw_img'],
    '../multimodal_gen/runtime/pipelines/diffusers_pipeline.py': ['batch.image_path'],
    '../multimodal_gen/runtime/disaggregation/orchestrator.py': ['error_msg'],
    '../multimodal_gen/runtime/managers/scheduler.py': ['output_batch.error'],
}
# Text that must be gone: file -> source fragments.
REMOVED_TEXT = {
    "function_call/lfm2_detector.py": ['parsing failed: {error}', 'parse tool calls: {error}'],
    "disaggregation/decode.py": ['f" with exception {e}"'],
    "disaggregation/prefill.py": ['f" with exception {e}"'],
    "disaggregation/encoder/receiver.py": [
        '{recv_obj.error_msg} {recv_obj.error_code = }',
        'returned error {resp.status}: {msg}',
        '{req_id}: {recv_obj.error_msg}',
        'failed: {waiting_req.error_msg}',
        'logger.debug("recv_obj=%s", recv_obj)',
    ],
    "disaggregation/encoder/http_server.py": ['health check failed: {error_msg}'],
    "disaggregation/encoder/runtime.py": ['from batch: {err}'],
    "disaggregation/encoder/server.py": ['encode failed: {msg}', '{url}: {result!r}'],
    "managers/scheduler_components/batch_result_processor.py": ['with token {next_token_id}', 'f"{tokens}: {e}"'],
    "../multimodal_gen/runtime/entrypoints/http_server.py": ['logger.error(error)\n'],
    "rust_server/server.py": ['undecodable request %s: %s'],
    "../multimodal_gen/runtime/entrypoints/openai/realtime/realtime_video_api.py": ['generate loop: %s", err_msg'],
    "../multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/glm_image.py": ['response.text[:2000]'],
}
# Source that the patched tree must contain.
REQUIRED_TEXT = {
    "managers/scheduler.py": [
        'reconstruction failed on ranks {failed_ranks}',
        'log_msg="Invalid request: session unavailable"',
        'log_msg="Multimodal input processing failed"',
    ],
}

failures = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        failures.append(what)


def no_secret(text, what):
    leaked = [b for b in SECRET_BITS if b in text]
    check(not leaked, f"{what} (leaked: {leaked})" if leaked else what)


def no_digest(text, value, what):
    """Neither a digest marker nor any 6+ hex prefix of the value's sha256 or md5 appears."""
    data = value.encode() if isinstance(value, str) else bytes(value)
    digests = (hashlib.sha256(data).hexdigest(), hashlib.md5(data).hexdigest())
    check("sha256" not in text and not any(d[:6] in text for d in digests), what)


def load_redaction(root: Path):
    spec = importlib.util.spec_from_file_location("near_log_redaction", root / "utils/log_redaction.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# inference-proxy src/proxy.rs message_is_client_fetch_4xx, transcribed.
def proxy_maps_to_400(message: str) -> bool:
    lower = message.lower()
    if "url=" not in lower and "for url:" not in lower:
        return False
    return re.search(r"\b4\d\d, message=|status=4\d\d\b|\b4\d\d client error:", lower) is not None


def unit(r) -> None:
    error = ValueError("decode <Buffer object at 0xAb12> and <Buffer\tat  0xF>")
    check(r.redact_text(error) == "decode <object> and <object>", "object representations in exceptions")
    functions = "<function <lambda> at 0x1234> and <function f.<locals>.g at 0xABCD>"
    check(r.redact_text(functions) == "<object> and <object>", "nested brackets in function names")
    ordinary = "offset 0x1f, <item at index 3>, <url len=9>"
    check(r.redact_text(ordinary) == ordinary, "ordinary offsets and placeholders stay intact")
    multiline = "<Buffer object\nat 0xAb12>"
    check(r.redact_text(multiline) == multiline, "object representations stay within a line")
    check(r.redact_url(URL) == f"<url len={len(URL)}>", f"url format: kind and length only: {r.redact_url(URL)!r}")
    no_secret(r.redact_url(URL), "url format: no scheme, host, path or query")
    no_digest(r.redact_url(URL), URL, "url format: no digest of the URL")
    red = r.redact_url(f"https://user:{PASSWORD}@h.example.com:8443/p")
    check(URL_SHAPE.fullmatch(red) is not None and "example" not in red and "https" not in red and PASSWORD not in red,
          "url format with userinfo and port")
    check(r.redact_url("not a url") == "<url len=9>", "url format without a scheme")
    check(r.redact_media_ref(DATA_URI) == f"<data-url len={len(DATA_URI)}>", "data: URI -> <data-url len=N>")
    check(r.redact_media_ref(B64).startswith("<base64 len="), "bare base64 -> <base64 len=N>")
    check(r.redact_media_ref(b"\x89PNG....") == "<bytes len=8>", "bytes -> <bytes len=N>")
    check(r.redact_media_ref({"url": URL}) == f"<dict url={r.redact_url(URL)}>", "dict with url")
    schema = '{"type":"object","properties":{"ssn":{"type":"string"}}}'
    rv = r.redact_value(schema)
    check(rv == f"<len={len(schema)}>", f"redact_value = length only: {rv!r}")
    no_digest(rv, schema, "redact_value carries no digest")
    check(r.redact_value(b"abc") == "<len=3>" and r.redact_value(None) == "<NoneType>", "redact_value on bytes and other types")

    text = f"404 Client Error: Not Found for url: {URL}"
    red = r.redact_text(text)
    check(red == f"404 Client Error: Not Found for url: {r.redact_url(URL)}", f"requests HTTPError text keeps its shape: {red!r}")
    check(proxy_maps_to_400(red), "inference-proxy still maps the redacted text to 400")
    check(not proxy_maps_to_400(r.redact_text("500 Server Error: x for url: " + URL)), "a 5xx fetch is still not mapped")
    u3 = ("HTTPSConnectionPool(host='cdn.example.com', port=443): Max retries exceeded with url: "
          f"/users/u-8812734/uploads/IMG_holiday.png?X-Amz-Signature={SIG} (Caused by NewConnectionError('x'))")
    red = r.redact_text(u3)
    no_secret(red, "urllib3 text format")
    check("host='<host>'" in red and "Caused by" in red, "urllib3 text keeps its structure")
    no_digest(red, "cdn.example.com", "urllib3 text: no digest of the host")
    for text, shape in (("Failed to resolve 'cdn.example.com' ([Errno -2] Name or service not known)", "resolve '<host>'"),
                        ("Connection to cdn.example.com timed out. (connect timeout=10)", "Connection to <host> timed out")):
        red = r.redact_text(text)
        no_secret(red, f"urllib3 text format: {red!r}")
        check(shape in red, f"urllib3 host placeholder: {red!r}")
        no_digest(red, "cdn.example.com", "urllib3 text: no digest of the host")
    red = r.redact_text(f"Error while loading data {DATA_URI}: bad")
    check(B64 not in red and "<data-url len=" in red, "data: URI inside text")
    path = "/sgl-workspace/sglang/python/sglang/srt/multimodal/processors/base_processor.py"
    check(path in r.redact_text(f'File "{path}", line 1'), "traceback source paths are left alone")
    check(r.redact_text("Qwen/Qwen3-8B model glm-5.3-flash") == "Qwen/Qwen3-8B model glm-5.3-flash", "ordinary text unchanged")

    try:
        try:
            inner_text = f"404 Client Error: Not Found for url: {URL}"
            raise ValueError(inner_text)
        except ValueError as inner:
            text = f"{MARKER} {inner}"
            raise RuntimeError(text) from inner
    except RuntimeError as e:
        tb = r.redacted_traceback(e)
        no_secret(tb, "redacted_traceback covers the cause chain")
        check("RuntimeError" in tb and "ValueError" in tb, "redacted_traceback keeps types")
        check(MARKER not in tb and "Not Found" not in tb and "<url" not in tb, "redacted_traceback prints no message")
        ot = r.opaque_traceback(e)
        check(MARKER not in ot and "u-8812734" not in ot and ot.endswith("RuntimeError") and "Traceback" in ot,
              "opaque_traceback hides the message")
        check(r.redacted_exception(e) == "RuntimeError", "redacted_exception is the type name")


def download(root: Path, r) -> None:
    import requests

    src = (root / "multimodal/media_io.py").read_text()
    tree = ast.parse(src)
    want = {"_redacted_request_exception", "open_remote_media", "download_remote_media"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
    check({n.name for n in nodes} == want, "download helpers found in multimodal/media_io.py")
    if len(nodes) != len(want):
        return

    class FakeResp:
        def __init__(self, status, url):
            self.status_code, self.url, self.headers = status, url, {}
            self.reason = "Not Found"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            real = requests.Response()
            real.status_code, real.url, real.reason = self.status_code, self.url, self.reason
            real.raise_for_status()

        def iter_content(self, chunk_size):
            yield b"x"

    class Session:
        mode = "404"

        def get(self, url, **kw):
            if self.mode == "404":
                return FakeResp(404, url)
            if self.mode == "timeout":
                raise requests.exceptions.ReadTimeout(f"HTTPSConnectionPool(host='cdn.example.com', port=443): Read timed out. (url: {url})")
            raise requests.exceptions.ConnectionError(
                "HTTPSConnectionPool(host='cdn.example.com', port=443): Max retries exceeded with url: "
                f"/users/u-8812734/uploads/IMG_holiday.png?X-Amz-Signature={SIG}"
            )

    session = Session()
    from contextlib import contextmanager

    @contextmanager
    def fake_open(url, timeout):
        # Stands in for _open_remote_media: the same requests errors, raised from it.
        with session.get(url) as response:
            response.raise_for_status()
            yield response.headers, iter([b"x"])

    ns = {
        "requests": requests, "contextmanager": contextmanager,
        "redact_text": r.redact_text, "redact_url": r.redact_url, "_open_remote_media": fake_open,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<media_io>", "exec"), ns)
    for mode, cls in (("404", requests.exceptions.HTTPError), ("timeout", requests.exceptions.Timeout),
                      ("conn", requests.exceptions.ConnectionError)):
        session.mode = mode
        try:
            ns["download_remote_media"](URL, timeout=5)
            check(False, f"{mode}: raised")
            continue
        except requests.exceptions.RequestException as e:
            msg = str(e)
            check(isinstance(e, cls), f"{mode}: keeps its requests exception type ({type(e).__name__})")
            no_secret(msg, f"{mode}: message carries no path/query: {msg!r}")
            check(e.__suppress_context__, f"{mode}: raised `from None` (traceback hides the raw message)")
            if mode == "404":
                check(msg == f"404 Client Error: Not Found for url: {r.redact_url(URL)}", f"404 wording kept: {msg!r}")
                check(proxy_maps_to_400(msg), "404: inference-proxy 500->400 mapping still matches")
                check(getattr(e, "response", None) is not None and e.response.status_code == 404, "404: .response kept")


def static(root: Path) -> None:
    bp = (root / "multimodal/multimodal_processor_mixin.py").read_text()
    check("data_str[:100]" not in bp, "processor mixin: no data_str[:100] in error texts")
    check("media_load_error(ValueError, modality, data, e)" in bp, "processor mixin: _load_single_item describes the item")
    errors = (root / "multimodal/media_errors.py").read_text()
    check("<url scheme=" in errors and "<string length=" in errors, "media_errors: the item is described without its content")
    check('logger.exception(\n                    "[load_mm_data(simple)] error loading' not in bp and "redacted_traceback(e)" in bp,
          "processor mixin: load_mm_data error is logged without the raw traceback")
    sb = (root / "entrypoints/openai/serving_base.py").read_text()
    check('logger.exception(f"Error in request: {e}")' not in sb, "serving_base: no raw 'Error in request: {e}'")
    for f in ("xgrammar_backend.py", "llguidance_backend.py", "outlines_backend.py"):
        t = (root / "constrained" / f).read_text()
        check("{key_string=}" not in t, f"{f}: no raw key_string in logs")
        check("{e=}" not in t and "e={type(e).__name__}" in t, f"{f}: exceptions logged by type name")
    lr = (root / "utils/log_redaction.py").read_text()
    check("hashlib" not in lr and "sha256" not in lr, "log_redaction: no digests")
    check('logger.info("DS32EncodingError")' in sb, "serving_base: DS32EncodingError logged by type name")
    for f in ("glm47_moe_detector.py", "glm4_moe_detector.py"):
        t = (root / "function_call" / f).read_text()
        check("Failed to parse '{value}'" not in t, f"{f}: number-parse warning does not quote the value")
        check(", exc_info=True)" not in t, f"{f}: no exc_info tracebacks with raw messages")
    common = (root / "multimodal/media_io.py").read_text()
    check("Timed out while downloading media URL: {url}" not in common, "media_io: timeout text redacted")
    sc = (root / "entrypoints/openai/serving_chat.py").read_text()
    for raw in ('logger.error(f"Reasoning parsing error: {e}")', 'logger.error(f"Tool call parsing error: {e}")', "text[:2000]"):
        check(raw not in sc, f"serving_chat: no {raw!r}")
    check(sc.count("parsing error: {type(e).__name__}") == 3, "serving_chat: parse errors log the exception type")
    # Log sites that exist from SGLang 1.0 on: no URL, schema or exception message.
    for path, banned in (
        ("multimodal/processors/mimo_audio.py", ("url={audio}", "{e}", "detail=")),
        ("sampling/grammar_mask.py", ('grammar: {req_grammar}',)),
        ("entrypoints/cohere/serving_embedding.py", ("{error.detail}", "logger.exception(")),
        ("entrypoints/openai/serving_chat.py", ('"Request %s: %s", adapted_request.rid, e)',)),
        ("entrypoints/openai/serving_responses.py", ('request.request_id, e)',)),
        ("function_call/minicpm5_detector.py", ('detect_and_parse: %s", e)',)),
        ("function_call/xing4_0_detector.py", ("logger.exception(",)),
        ("managers/scheduler_components/request_receiver.py", ('"Failed to prepare multimodal features for rid=%s",\n                    req.rid,\n                )',)),
    ):
        text = (root / path).read_text()
        check(not any(b in text for b in banned), f"{path}: new log sites carry no request content")

    hs = (root / "entrypoints/http_server.py").read_text()
    check('[http_server] Error: {e}' not in hs and "Client disconnected: {e}" not in hs,
          "http_server: native generate path does not log the exception message")
    check(hs.count('logger.error(f"[http_server] Error: {type(e).__name__}")') == 2
          and "Client disconnected: {type(e).__name__}" in hs,
          "http_server: native generate path logs the exception type")
    q3 = (root / "function_call/qwen3_coder_detector.py").read_text()
    check("'{param_value}'" not in q3 and 'f"Error in detect_and_parse: {e}"' not in q3, "qwen3_coder: log format")
    bf = (root / "function_call/base_format_detector.py").read_text()
    check('f"Error in parse_streaming_increment: {e}"' not in bf, "base_format_detector: log format")
    gm = (root / "constrained/grammar_manager.py").read_text()
    check("grammar_key={req.grammar_key}" not in gm and "raised an exception: {e}" not in gm, "grammar_manager: log format")
    check(gm.count("set_finish_with_abort(error_msg, log_msg=log_msg)") == 3, "grammar_manager: the three grammar aborts pass log_msg")
    ic = (root / "managers/scheduler_components/invariant_checker.py").read_text()
    check("cur_batch_for_debug.reqs=}" in ic, "invariant_checker: dump uses Req.__repr__")
    mm = (root.parent / "multimodal_gen/runtime/entrypoints/openai/utils.py").read_text()
    check("redact_url(image_url)" in mm and "URL {image_url}" not in mm, "multimodal_gen: image download url format")
    check("type(e).__name__," in mm, "multimodal_gen: image download retry logs the exception type")


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _extract(path: Path, cls: str, names: set) -> dict:
    """Method sources of ``cls`` in ``path`` as top-level function nodes."""
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {n.name: n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in names}
    return {}


def _run_defs(nodes, ns):
    for n in nodes:
        n.decorator_list = []
    exec(compile(ast.Module(body=list(nodes), type_ignores=[]), "<extracted>", "exec"), ns)
    return ns


def followup(root: Path, r) -> None:
    cap = _Capture()
    log = logging.getLogger("near_followup_test")
    log.addHandler(cap)
    log.setLevel(logging.DEBUG)
    log.propagate = False

    # qwen3_coder warnings.
    defs = _extract(root / "function_call/qwen3_coder_detector.py", "Qwen3CoderDetector",
                    {"_convert_param_value", "_get_arguments_config"})
    check(set(defs) == {"_convert_param_value", "_get_arguments_config"}, "qwen3_coder methods found")
    if len(defs) == 2:
        def literal_eval(v):
            raise ValueError(v)
        ns = _run_defs(defs.values(), {"json": json, "logger": log, "redact_value": r.redact_value,
                                       "safe_literal_eval": literal_eval,
                                       "get_schema_properties": lambda p: p.get("properties", {}), "Any": typing.Any,
                                       "Optional": typing.Optional, "Tool": object})
        self_ = types.SimpleNamespace(_get_param_type=lambda schema: schema["type"])
        config = {t: {"type": t} for t in ("integer", "number", "boolean", "object", "custom")}
        for name in config:
            ns["_convert_param_value"](self_, MARKER, name, config, "lookup_tool")
        ns["_convert_param_value"](self_, "1", MARKER, config, "lookup_tool")
        ns["_get_arguments_config"](self_, MARKER, [])
        lines = list(cap.lines)
        check(len(lines) == 8, f"qwen3_coder: 8 warnings captured ({len(lines)})")
        check(all(MARKER not in m for m in lines), "qwen3_coder: warnings do not contain the marker")
        check(sum(f"Parsed value <len={len(MARKER)}>" in m for m in lines) == 6, "qwen3_coder: value format")
        check(not any("lookup_tool" in m or "integer'" in m for m in lines), "qwen3_coder: no tool or parameter names")
        check(not any("sha256" in m for m in lines), "qwen3_coder: no digests")
        cap.lines.clear()

    # base_format_detector warning.
    defs = _extract(root / "function_call/base_format_detector.py", "BaseFormatDetector", {"parse_base_json"})
    check("parse_base_json" in defs, "base_format_detector.parse_base_json found")
    if defs:
        env = types.SimpleNamespace(SGLANG_FORWARD_UNKNOWN_TOOLS=types.SimpleNamespace(get=lambda: False))
        ns = _run_defs(defs.values(), {"json": json, "logger": log, "redact_value": r.redact_value, "envs": env,
                                       "ToolCallItem": dict, "List": typing.List, "Any": typing.Any, "Tool": object})
        self_ = types.SimpleNamespace(_get_tool_indices=lambda tools: {"known_tool": 0})
        out = ns["parse_base_json"](self_, {"name": MARKER, "parameters": {}}, [])
        check(out == [] and len(cap.lines) == 1, "base_format_detector: unknown tool dropped and warned once")
        check(all(MARKER not in m for m in cap.lines) and cap.lines[0].endswith(f"undefined function: <len={len(MARKER)}>"),
              f"base_format_detector: warning format: {cap.lines!r}")
        cap.lines.clear()

    # Req.__repr__ and set_finish_with_abort.
    defs = _extract(root / "managers/req.py", "Req", {"__repr__", "set_finish_with_abort"})
    check(set(defs) == {"__repr__", "set_finish_with_abort"}, "Req.__repr__ / set_finish_with_abort found")
    if len(defs) == 2:
        ns = _run_defs(defs.values(), {"logger": log, "HTTPStatus": types.SimpleNamespace(BAD_REQUEST=400),
                                       "Optional": typing.Optional, "array": lambda t, v: list(v),
                                       "get_parallel": lambda: types.SimpleNamespace(tp_rank=0),
                                       "FINISH_ABORT": lambda *a: a})
        # Unset attributes read as None: the method reads more scheduler state in each release.
        fields = type("_Fields", (types.SimpleNamespace,), {"__getattr__": lambda self, name: None})
        req = fields(rid="rid-1", origin_input_ids=[101, 202, 303], output_ids=[404],
                                    grammar=types.SimpleNamespace(key=MARKER),
                                    sampling_params=types.SimpleNamespace(stop=[MARKER], json_schema=MARKER),
                                    release_mm_inputs_on_abort=lambda: None, multimodal_inputs=None, dllm_config=None, bidir_prefix_len=-1,
                                    session=None)
        req.request_finish = lambda finish: setattr(req, "to_finish", finish)
        rep_ = ns["__repr__"](req)
        check(rep_ == "Req(rid=rid-1, input_len=3, output_len=1, has_grammar=True)", f"Req repr format: {rep_!r}")
        check("101" not in rep_ and MARKER not in rep_, "Req repr does not contain the marker")
        try:
            ns["set_finish_with_abort"](req, f"client text {MARKER}", log_msg="log text")
            check(cap.lines == ["log text, self.rid='rid-1'"], f"set_finish_with_abort logs log_msg: {cap.lines!r}")
            check(MARKER in req.to_finish[0], "set_finish_with_abort keeps error_msg")
        except TypeError as e:
            check(False, f"set_finish_with_abort takes log_msg ({type(e).__name__})")
        cap.lines.clear()
        ns["set_finish_with_abort"](req, "plain client text")
        check(cap.lines == ["plain client text, self.rid='rid-1'"], "set_finish_with_abort without log_msg is unchanged")
        cap.lines.clear()

    # summarize_grammar_error.
    pointer_err = f"JSON Schema at #/properties/{MARKER}/items is not supported by xgrammar: keyword(s) minContains would be ignored"
    s = r.summarize_grammar_error(pointer_err)
    check(s == "JSON Schema at <pointer> is not supported by xgrammar: keyword(s) minContains would be ignored",
          f"grammar error: unsupported-feature format: {s!r}")
    s = r.summarize_grammar_error(f"JSON Schema at #/properties/a is not supported by xgrammar: string format '{MARKER}' is not implemented")
    check(MARKER not in s and f"string format <len={len(MARKER) + 2}>" in s, f"grammar error: format name: {s!r}")
    other = f"Invalid JSON schema near '{MARKER}'"
    s = r.summarize_grammar_error(other)
    check(s == f"<len={len(other)}>", f"grammar error: other text: {s!r}")
    for fixed in ("Grammar preprocessing timed out", "Unknown grammar error", "Invalid json: NUL bytes (\\u0000) are not allowed"):
        check(r.summarize_grammar_error(fixed) == fixed, f"grammar error: fixed text kept: {fixed!r}")
    log.removeHandler(cap)


_LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log",
                "warning_once", "info_once", "log_info", "log_warning"}
_DESCRIBERS = {"len", "type", "redact_value", "redact_text", "redact_media_ref", "redact_url"}


def _bare(node, wanted: set) -> list:
    """Expressions of ``wanted`` in ``node`` that are not inside a describing call."""
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) in _DESCRIBERS:
        return []
    if isinstance(node, ast.expr) and ast.unparse(node) in wanted:
        return [ast.unparse(node)]
    return [hit for child in ast.iter_child_nodes(node) for hit in _bare(child, wanted)]


def sites(root: Path) -> None:
    for name, exprs in LOG_SITES.items():
        tree = ast.parse((root / name).read_text())
        bare = []
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            method = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if method in _LOG_METHODS:
                bare += [f"{call.lineno}:{hit}" for arg in call.args for hit in _bare(arg, set(exprs))]
        check(not bare, f"{name}: log calls describe request values only {bare or ''}")
    for name, fragments in REMOVED_TEXT.items():
        text = (root / name).read_text()
        present = [f for f in fragments if f in text]
        check(not present, f"{name}: former log text is gone {present or ''}")
    for name, fragments in REQUIRED_TEXT.items():
        text = (root / name).read_text()
        check(all(f in text for f in fragments), f"{name}: replacement log text is present")


def guard(r) -> None:
    """The record factory keeps exception messages out of records."""
    cap = _Capture()
    cap.setFormatter(logging.Formatter("%(message)s"))
    formatted = []
    cap.emit = lambda record: formatted.append(cap.format(record))
    log = logging.getLogger("near_guard_test")
    log.addHandler(cap)
    log.setLevel(logging.DEBUG)
    log.propagate = False
    r.install_log_guard()
    try:
        try:
            raise KeyError(MARKER)
        except KeyError as cause:
            raise ValueError(f"bad input {MARKER}") from cause
    except ValueError as e:
        saved = e
        log.error(f"f-string: {e}")
        log.error(f"repr: {e!r} {e.__cause__}")
        log.error("lazy: %s %r", e, e)
        log.error(e)
        log.exception("attached")
        log.debug("formatted traceback:\n%s", traceback.format_exc())
        log.error(f"traceback text:\n{traceback.format_exc()}")
    log.warning("after the block: %s", saved)
    log.warning("attached later", exc_info=saved)
    log.info("unrelated %s %d", "text", 7)
    check(len(formatted) == 10, f"guard: ten records ({len(formatted)})")
    check(all(MARKER not in line for line in formatted), "guard: no exception message in any record")
    check(all("ValueError" in line for line in formatted[:9]), "guard: the type name is kept")
    check("Traceback" in formatted[4] and "KeyError" in formatted[4], "guard: exc_info keeps frames and type names")
    check(formatted[9] == "unrelated text 7", "guard: other records are unchanged")
    log.removeHandler(cap)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    args = ap.parse_args()
    r = load_redaction(args.root)
    unit(r)
    download(args.root, r)
    followup(args.root, r)
    static(args.root)
    sites(args.root)
    guard(r)
    print(f"SUMMARY request-content log redaction: {len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
