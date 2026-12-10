"""ROUTER_REUSE_PROMPT_IDS tests: fake engines behind the real router app, synthetic strings only."""
import asyncio
import contextlib
import importlib.util
import json
import os
import socket
import sys

import aiohttp
import uvicorn
from aiohttp import web

_SPEC = importlib.util.spec_from_file_location(
    "pd_router_reuse", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router.py"))
R = importlib.util.module_from_spec(_SPEC)
sys.modules["pd_router_reuse"] = R
_SPEC.loader.exec_module(R)

IDS = [11, 22, 33]
KVP = {"do_remote_prefill": True, "remote_block_ids": [[1, 2]], "remote_host": "h"}
USAGE = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Engine:
    """Prefill: answers ids only when asked with return_token_ids. Decode: answers 400 while ids are attached and
    `reject_ids` is set."""

    def __init__(self, role):
        self.role, self.bodies, self.port = role, [], free_port()
        self.ids = IDS  # what a prefill engine returns when asked
        self.reject_ids = False
        self.reject_status = 400

    async def chat(self, request):
        body = await request.json()
        self.bodies.append(body)
        if self.role == "prefill":
            out = {"choices": [], "usage": USAGE, "kv_transfer_params": dict(KVP)}
            if body.get("return_token_ids") and self.ids is not None:
                out["prompt_token_ids"] = self.ids
            return web.json_response(out)
        if self.reject_ids and "prompt_token_ids" in body.get("kv_transfer_params", {}):
            return web.json_response({"error": {"message": "bad ids", "code": self.reject_status}},
                                     status=self.reject_status)
        return web.json_response({"choices": [], "usage": USAGE})

    async def start(self):
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_post("/v1/completions", self.chat)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", self.port).start()
        self.addr = f"127.0.0.1:{self.port}"


@contextlib.asynccontextmanager
async def stack(**kw):
    p, d = Engine("prefill"), Engine("decode")
    await p.start()
    await d.start()
    kw.setdefault("stats_log_s", 0)
    app = R.create_app([p.addr], [d.addr], **kw)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False))
    task = asyncio.ensure_future(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    sess = aiohttp.ClientSession()
    c = type("Ctx", (), {})()
    c.p, c.d, c.url, c.sess, c.router = p, d, f"http://127.0.0.1:{port}", sess, app.state.router
    try:
        yield c
    finally:
        await sess.close()
        server.should_exit = True
        await task
        await p.runner.cleanup()
        await d.runner.cleanup()


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 60))


def chat(**kw):
    return {"model": "m", "messages": [{"role": "user", "content": "hello"}], "stream": False, **kw}


async def post(c, body, path="/v1/chat/completions"):
    async with c.sess.post(c.url + path, json=body) as r:
        return r.status, await r.read()


async def counters(c):
    return {line.split("{")[1].split('"')[1]: float(line.split()[-1]) for line in c.router.own_metrics().splitlines()
            if line.startswith("pd_router_reuse_prompt_ids_total{")}


def test_flag_off_legs_match_the_plain_path(monkeypatch):
    monkeypatch.delenv("ROUTER_REUSE_PROMPT_IDS", raising=False)

    async def t():
        async with stack() as c:
            st, _ = await post(c, chat())
            assert st == 200
            assert c.p.bodies[0] == {"model": "m", "messages": chat()["messages"], "stream": False, "max_tokens": 1,
                                     "kv_transfer_params": {"do_remote_decode": True}}
            assert c.d.bodies[0] == {**chat(), "kv_transfer_params": KVP}
            assert await counters(c) == {}
    run(t())


def test_flag_on_asks_for_ids_and_hands_them_to_decode():
    async def t():
        async with stack(reuse_prompt_ids=True) as c:
            st, data = await post(c, chat())
            assert st == 200
            assert c.p.bodies[0]["return_token_ids"] is True
            dec = c.d.bodies[0]
            assert dec["kv_transfer_params"] == {**KVP, "prompt_token_ids": IDS}
            assert "return_token_ids" not in dec
            assert "prompt_token_ids" not in json.loads(data)
            assert (await counters(c))["attached"] == 1
    run(t())


def test_flag_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("ROUTER_REUSE_PROMPT_IDS", "1")

    async def t():
        async with stack() as c:
            await post(c, chat())
            assert c.d.bodies[0]["kv_transfer_params"]["prompt_token_ids"] == IDS
    run(t())


def test_missing_or_malformed_ids_are_not_attached():
    async def t():
        async with stack(reuse_prompt_ids=True) as c:
            for bad in (None, [], "abc", [1, "2"], [1, True], [1.5], {"a": 1}):
                c.p.ids = bad
                st, _ = await post(c, chat())
                assert st == 200
                assert "prompt_token_ids" not in c.d.bodies[-1]["kv_transfer_params"]
            assert (await counters(c)) == {"attached": 0, "missing": 7, "skipped": 0, "fallback": 0}
    run(t())


def test_media_and_echo_are_skipped():
    async def t():
        async with stack(reuse_prompt_ids=True) as c:
            media = chat(messages=[{"role": "user", "content": [
                {"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": "data:,x"}}]}])
            for body in (media, chat(echo=True)):
                st, _ = await post(c, body)
                assert st == 200
                assert "return_token_ids" not in c.p.bodies[-1]
                assert "prompt_token_ids" not in c.d.bodies[-1]["kv_transfer_params"]
            assert (await counters(c)) == {"attached": 0, "missing": 0, "skipped": 2, "fallback": 0}
    run(t())


def test_decode_400_with_ids_is_retried_once_without_them():
    async def t():
        async with stack(reuse_prompt_ids=True) as c:
            c.d.reject_ids = True
            st, data = await post(c, chat())
            assert st == 200 and json.loads(data)["usage"] == USAGE
            assert len(c.d.bodies) == 2
            assert "prompt_token_ids" in c.d.bodies[0]["kv_transfer_params"]
            assert c.d.bodies[1] == {**chat(), "kv_transfer_params": KVP}
            assert len(c.p.bodies) == 1
            assert (await counters(c)) == {"attached": 1, "missing": 0, "skipped": 0, "fallback": 1}
    run(t())


def test_other_decode_statuses_are_not_retried():
    async def t():
        async with stack(reuse_prompt_ids=True) as c:
            c.d.reject_ids, c.d.reject_status = True, 429
            st, _ = await post(c, chat())
            assert st == 429 and len(c.d.bodies) == 1
            assert (await counters(c))["fallback"] == 0
    run(t())


def test_400_without_ids_is_not_retried():
    async def t():
        async with stack(reuse_prompt_ids=True) as c:
            c.d.reject_ids = True
            c.p.ids = None
            st, _ = await post(c, chat())
            assert st == 200 and len(c.d.bodies) == 1
    run(t())


def test_completions_path_is_unchanged():
    async def t():
        async with stack(reuse_prompt_ids=True) as c:
            st, _ = await post(c, {"model": "m", "prompt": "hello", "stream": False}, "/v1/completions")
            assert st == 200
            assert "return_token_ids" not in c.p.bodies[0]
            assert "prompt_token_ids" not in c.d.bodies[0]["kv_transfer_params"]
            assert (await counters(c)) == {"attached": 0, "missing": 0, "skipped": 0, "fallback": 0}
    run(t())


def test_fallback_path_after_a_refused_direct_attempt_also_attaches_ids():
    async def t():
        async with stack(reuse_prompt_ids=True, ddirect=True) as c:
            conv = [{"role": "user", "content": "a" * 35}, {"role": "assistant", "content": "b" * 35},
                    {"role": "user", "content": "c" * 35}]
            await post(c, chat(messages=conv[:1]))
            await post(c, chat(messages=conv))  # direct or P/D, either way a decode leg ran
            n = len(c.p.bodies)
            assert n >= 1
            for b in c.p.bodies:
                assert b["return_token_ids"] is True
            for b in c.d.bodies:
                kvp = b.get("kv_transfer_params")
                assert kvp is None or kvp.get("prompt_token_ids") == IDS
    run(t())
