"""PD_DECODE_MAX_S tests: a real uvicorn router in front of fake aiohttp engines, synthetic strings only."""
import asyncio
import contextlib
import importlib
import json
import os
import socket
import sys

import aiohttp
import pytest
import uvicorn
from aiohttp import web

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
R = importlib.import_module("router")

KV = {"do_remote_prefill": True, "remote_block_ids": [[1, 2]], "remote_host": "h"}
DONE = b"data: [DONE]\n\n"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def event(i):
    return f'data: {{"i": {i}}}\n\n'.encode()


class Engine:
    """Fake engine. Decode modes: finite | forever | stall | split | slow."""

    def __init__(self, role):
        self.role, self.mode = role, "finite"
        self.cancelled = self.active = self.requests = 0
        self.port = free_port()

    async def chat(self, request):
        body = await request.json()
        self.requests += 1
        self.active += 1
        try:
            if self.role == "prefill":
                return web.json_response({"choices": [], "kv_transfer_params": KV})
            if not body.get("stream"):
                if self.mode == "slow":
                    await asyncio.sleep(30)
                return web.json_response({"choices": [], "usage": {"completion_tokens": 3}})
            resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
            await resp.prepare(request)
            if self.mode == "finite":
                for i in range(40):
                    await resp.write(event(i))
                    await asyncio.sleep(0.01)
                await resp.write(DONE)
            elif self.mode == "forever":
                i = 0
                while True:
                    await resp.write(event(i))
                    i += 1
                    await asyncio.sleep(0.1)
            elif self.mode == "done_hold":
                for i in range(3):
                    await resp.write(event(i))
                await resp.write(DONE)
                await asyncio.sleep(30)  # connection stays open past the deadline, no EOF
            elif self.mode == "stall":
                await resp.write(event(0))
                await asyncio.sleep(30)
            elif self.mode == "split":
                await resp.write(event(0))
                await asyncio.sleep(0.7)
                await resp.write(b'data: {"i": 1')  # half of an event, sent shortly before the deadline
                await asyncio.sleep(0.8)
                await resp.write(b'}\n\n')
                await asyncio.sleep(30)
            return resp
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.active -= 1

    async def simple(self, request):
        return web.Response(text="")

    async def start(self):
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/health", self.simple)
        app.router.add_get("/metrics", self.simple)
        self.runner = web.AppRunner(app, handler_cancellation=True)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", self.port).start()
        self.addr = f"127.0.0.1:{self.port}"

    async def stop(self):
        await self.runner.cleanup()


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
    ctx = type("Ctx", (), {})()
    ctx.p, ctx.d, ctx.url, ctx.sess, ctx.router = p, d, f"http://127.0.0.1:{port}", sess, app.state.router
    try:
        yield ctx
    finally:
        await sess.close()
        server.should_exit = True
        await task
        await p.stop()
        await d.stop()


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 60))


async def wait_for(cond, t=5.0):
    end = asyncio.get_event_loop().time() + t
    while asyncio.get_event_loop().time() < end:
        if cond():
            return True
        await asyncio.sleep(0.05)
    return cond()


def body(stream=True):
    return {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": stream}


async def post(c, b):
    async with c.sess.post(c.url + "/v1/chat/completions", json=b) as r:
        return r.status, await r.read()


def events(raw):
    return [e for e in raw.split(b"\n\n") if e]


def check_limit_error(ev):
    payload = ev[len(b"data: "):] if ev.startswith(b"data: ") else ev
    assert json.loads(payload) == {"error": {
        "message": "generation time limit exceeded", "type": "TooManyRequestsError", "param": None, "code": 429}}


def test_limit_off_long_stream_passes_through_unchanged():
    async def t():
        async with stack() as c:
            assert c.router.decode_max_s == 0
            st, raw = await post(c, body())
            assert st == 200
            assert raw == b"".join(event(i) for i in range(40)) + DONE
            assert c.router.counts["decode_time_limit_stream"] == 0
    run(t())


def test_limit_on_but_stream_finishes_in_time_is_unchanged():
    async def t():
        async with stack(decode_max_s=30) as c:
            st, raw = await post(c, body())
            assert st == 200
            assert raw == b"".join(event(i) for i in range(40)) + DONE
            assert c.router.counts["decode_time_limit_stream"] == 0
    run(t())


def test_stream_is_cut_with_one_error_event_and_no_done():
    async def t():
        async with stack(decode_max_s=1.0) as c:
            c.d.mode = "forever"
            st, raw = await post(c, body())
            assert st == 200
            evs = events(raw)
            assert len(evs) >= 3 and DONE not in raw
            for i, ev in enumerate(evs[:-1]):
                assert ev + b"\n\n" == event(i)
            check_limit_error(evs[-1])
            assert raw.endswith(b"\n\n")
            assert await wait_for(lambda: c.d.cancelled == 1)
            assert await wait_for(lambda: c.router.inflight["decode"] == [0])
            assert c.router.counts["decode_time_limit_stream"] == 1
            assert 'pd_router_decode_time_limit_total{stream="true"} 1' in c.router.own_metrics()
            assert 'pd_router_decode_time_limit_total{stream="false"} 0' in c.router.own_metrics()
            assert c.router.counts["decode_first_byte_timeout"] == 0
    run(t())


def test_completed_answer_is_never_followed_by_the_limit_error():
    async def t():
        async with stack(decode_max_s=0.5) as c:
            c.d.mode = "done_hold"
            st, raw = await post(c, body())
            assert st == 200
            assert raw == b"".join(event(i) for i in range(3)) + DONE
            assert c.router.counts["decode_time_limit_stream"] == 0
            assert await wait_for(lambda: c.d.cancelled == 1)
            assert await wait_for(lambda: c.router.inflight["decode"] == [0])
    run(t())


def test_stalled_stream_is_cut_on_time():
    async def t():
        async with stack(decode_max_s=0.5) as c:
            c.d.mode = "stall"
            t0 = asyncio.get_event_loop().time()
            st, raw = await post(c, body())
            elapsed = asyncio.get_event_loop().time() - t0
            assert st == 200 and elapsed < 3
            evs = events(raw)
            assert len(evs) == 2 and evs[0] + b"\n\n" == event(0) and DONE not in raw
            check_limit_error(evs[1])
            assert await wait_for(lambda: c.d.cancelled == 1)
    run(t())


def test_partial_event_never_reaches_the_client():
    async def t():
        async with stack(decode_max_s=1.0) as c:
            c.d.mode = "split"
            st, raw = await post(c, body())
            assert st == 200
            evs = events(raw)
            assert len(evs) == 2 and evs[0] + b"\n\n" == event(0)
            assert b'"i": 1' not in raw
            check_limit_error(evs[1])
    run(t())


def test_nonstream_over_bound_is_429_and_cancels_upstream():
    async def t():
        async with stack(decode_max_s=0.3, kv_timeout=0.4) as c:
            c.d.mode = "slow"
            st, raw = await post(c, body(stream=False))
            assert st == 429
            check_limit_error(raw)
            assert await wait_for(lambda: c.d.cancelled == 1)
            assert c.router.counts["decode_time_limit_nonstream"] == 1
            assert c.router.counts["decode_first_byte_timeout"] == 0
            assert 'pd_router_decode_time_limit_total{stream="false"} 1' in c.router.own_metrics()
    run(t())


def test_nonstream_within_bound_is_unchanged():
    async def t():
        async with stack(decode_max_s=5, kv_timeout=5) as c:
            st, raw = await post(c, body(stream=False))
            assert st == 200 and json.loads(raw)["usage"]["completion_tokens"] == 3
    run(t())


def test_smaller_nonstream_timeout_keeps_504():
    async def t():
        async with stack(decode_max_s=1.0, kv_timeout=0.5, nonstream_timeout=0.3) as c:
            c.d.mode = "slow"
            st, raw = await post(c, body(stream=False))
            assert st == 504
            assert json.loads(raw)["error"]["type"] == "GatewayTimeoutError"
            assert await wait_for(lambda: c.d.cancelled == 1)
            assert c.router.counts["decode_time_limit_nonstream"] == 0
            assert c.router.counts["decode_first_byte_timeout"] == 1
    run(t())


def test_smaller_decode_bound_wins_over_nonstream_timeout():
    async def t():
        async with stack(decode_max_s=0.2, kv_timeout=0.3, nonstream_timeout=5) as c:
            c.d.mode = "slow"
            st, _ = await post(c, body(stream=False))
            assert st == 429
    run(t())


def test_negative_limit_is_rejected_at_start(monkeypatch):
    for bad in (-1, -0.001, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="PD_DECODE_MAX_S"):
            R.Router(["a:1"], ["b:2"], decode_max_s=bad)
    monkeypatch.setenv("PD_DECODE_MAX_S", "-5")
    with pytest.raises(ValueError, match="PD_DECODE_MAX_S"):
        R.Router(["a:1"], ["b:2"])
    monkeypatch.setattr(sys, "argv", ["router.py", "--prefill", "a:1", "--decode", "b:2"])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 2
    monkeypatch.setenv("PD_DECODE_MAX_S", "2.5")
    assert R.Router(["a:1"], ["b:2"]).decode_max_s == 2.5
    monkeypatch.delenv("PD_DECODE_MAX_S")
    assert R.Router(["a:1"], ["b:2"]).decode_max_s == 0
