"""Unit tests for patch 35 class-aware HTTP 429 admission control (no GPU needed).

Run inside the built image:
    python3 -m pytest -q -p no:cacheprovider tests/test_admission_p26.py
"""

import asyncio
import importlib.util
import os
import sys
import types
from types import SimpleNamespace

import pytest

if "vllm.logger" not in sys.modules:
    try:
        import vllm.logger
    except Exception:
        import logging

        _vl = types.ModuleType("vllm.logger")
        _vl.init_logger = lambda name: logging.getLogger(name)
        sys.modules.setdefault("vllm", types.ModuleType("vllm"))
        sys.modules["vllm.logger"] = _vl

_PATH = os.environ.get(
    "P26_ADMISSION",
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/admission_p26.py",
)
_spec = importlib.util.spec_from_file_location("admission_p26", _PATH)
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


class FakeReq:
    def __init__(self, rid, prompt, computed=0, hit=0, kvp=None, finished=False):
        self.request_id = rid
        self.num_prompt_tokens = prompt
        self.num_computed_tokens = computed
        self.num_preemptions = 0
        self.kv_transfer_params = kvp
        self.abort_immediately = False
        self.resumable = False
        self.sampling_params = object()
        self._hit = hit
        self._finished = finished
        self.block_hashes = [object()] * max(1, prompt // 16)

    def is_finished(self):
        return self._finished

    def get_max_cache_hit_length(self, explicit=None):
        return max(0, self.num_prompt_tokens - 1)


class FakeSched:
    """Mimics vLLM KVCacheManager (prefix_cache_lookup_enabled + coordinator)."""

    def __init__(self, prefix_enabled=True):
        self.requests = {}
        self._prefix_enabled = prefix_enabled
        self._hits_by_len = {}
        self.kv_cache_manager = SimpleNamespace(
            prefix_cache_lookup_enabled=lambda r: self._prefix_enabled,
            coordinator=SimpleNamespace(
                find_longest_cache_hit=lambda hashes, max_hit: (
                    (),
                    min(max_hit, self._hits_by_len.get(len(hashes), 0)),
                    0,
                )
            ),
        )

    def has_request(self, rid):
        return rid in self.requests

    def admit(self, ctl, r):
        self._hits_by_len[len(r.block_hashes)] = r._hit
        v = ctl.verdict(self, r)
        if v is None:
            self.requests[r.request_id] = r
        return v


def ctl(s=40960, l=1, cutoff=32768, y=16384, reject_all=False):
    return A.AdmissionP26(s, l, cutoff, y, reject_all)


def test_all_off_by_default(monkeypatch):
    for k in list(os.environ):
        if k.startswith("VLLM_ADMIT_"):
            monkeypatch.delenv(k)
    cfg = SimpleNamespace(kv_transfer_config=None)
    c = A.AdmissionP26.from_env(SimpleNamespace(vllm_config=cfg))
    assert not c.enabled
    assert not A.admission_enabled_for_config(cfg)
    assert c.verdict(FakeSched(), FakeReq("x", 10**6)) is None


def test_role_gate_matches_engine_and_api(monkeypatch):
    monkeypatch.setenv("VLLM_ADMIT_SHORT_MAX_TOKENS", "28672")
    monkeypatch.delenv("VLLM_ADMIT_ROLE", raising=False)
    cfg_none = SimpleNamespace(kv_transfer_config=None)
    cfg_prod = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer")
    )
    assert not A.AdmissionP26.from_env(SimpleNamespace(vllm_config=cfg_none)).enabled
    assert not A.admission_enabled_for_config(cfg_none)
    assert A.AdmissionP26.from_env(SimpleNamespace(vllm_config=cfg_prod)).enabled
    assert A.admission_enabled_for_config(cfg_prod)
    monkeypatch.setenv("VLLM_ADMIT_ROLE", "prefill")
    assert A.AdmissionP26.from_env(SimpleNamespace(vllm_config=cfg_none)).enabled
    assert A.admission_enabled_for_config(cfg_none)
    monkeypatch.setenv("VLLM_ADMIT_ROLE", "off")
    assert not A.AdmissionP26.from_env(SimpleNamespace(vllm_config=cfg_prod)).enabled
    assert not A.admission_enabled_for_config(cfg_prod)


def test_prefix_cache_disabled_probes_zero():
    sch = FakeSched(prefix_enabled=False)
    c = ctl(s=40960, l=1, cutoff=32768, y=0)
    assert sch.admit(c, FakeReq("L1", 100000, hit=90000)) is None
    assert sch.requests["L1"].p26_long is True
    assert sch.requests["L1"].p26_uncached == 100000
    assert sch.admit(c, FakeReq("L2", 100000, hit=90000)) == A.REASON_LONG


def test_coordinator_find_longest_cache_hit_makes_warm_long_short():
    sch = FakeSched(prefix_enabled=True)
    c = ctl(s=40960, l=1, cutoff=32768, y=0)
    assert sch.admit(c, FakeReq("L1", 128000, hit=0)) is None
    assert sch.admit(c, FakeReq("W1", 128000, hit=120000)) is None
    assert sch.requests["W1"].p26_long is False
    assert sch.requests["W1"].p26_uncached == 8000
    assert sch.admit(c, FakeReq("L2", 128000, hit=0)) == A.REASON_LONG


def test_short_budget_lone_admit_and_progress_release():
    sch, c = FakeSched(prefix_enabled=False), ctl(s=28672, l=1, cutoff=28672, y=0)
    assert sch.admit(c, FakeReq("s1", 20000)) is None
    assert sch.admit(c, FakeReq("s2", 8000)) is None
    assert sch.admit(c, FakeReq("s3", 1000)) == A.REASON_SHORT
    sch.requests["s1"].num_computed_tokens = 12000
    assert sch.admit(c, FakeReq("s3", 1000)) is None


def test_long_yield_protects_shorts():
    sch, c = FakeSched(prefix_enabled=False), ctl(s=28672, l=2, cutoff=28672, y=8192)
    assert sch.admit(c, FakeReq("s1", 12000)) is None
    assert sch.admit(c, FakeReq("L1", 128000)) == A.REASON_LONG_YIELD
    assert sch.admit(c, FakeReq("s2", 8000)) is None
    sch.requests["s1"].num_computed_tokens = 12000
    del sch.requests["s2"]
    assert sch.admit(c, FakeReq("L1", 128000)) is None


def test_long_reject_all_and_decode_exempt():
    sch, c = FakeSched(prefix_enabled=False), ctl(
        s=8192, l=1, cutoff=2048, y=0, reject_all=True
    )
    assert sch.admit(c, FakeReq("L1", 8000)) == A.REASON_LONG
    assert sch.admit(c, FakeReq("D1", 128000, kvp={"do_remote_prefill": True})) is None


def test_cutoff_zero_disables_long_classification():
    sch, c = FakeSched(prefix_enabled=False), ctl(
        s=200000, l=1, cutoff=0, y=1, reject_all=True
    )
    assert sch.admit(c, FakeReq("r1", 100000)) is None
    assert sch.requests["r1"].p26_long is False
    assert sch.admit(c, FakeReq("r2", 50000)) is None
    assert sch.requests["r2"].p26_long is False
    assert sch.admit(c, FakeReq("r3", 60000)) == A.REASON_SHORT


def test_core_verdict_exception_fails_open():
    from vllm.v1.engine.core import EngineCoreProc

    proc = object.__new__(EngineCoreProc)
    proc.scheduler = FakeSched()

    class BrokenAdmission:
        enabled = True

        def verdict(self, sched, req):
            raise RuntimeError("boom")

    proc._p26_admission = BrokenAdmission()
    assert proc._check_add_admission(FakeReq("r-boom", 1024)) is True


def test_collector_admit_ack_and_rejection_wakeup():
    from vllm.exceptions import EngineOverloadedError
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.output_processor import RequestOutputCollector

    async def _run():
        q = RequestOutputCollector(RequestOutputKind.DELTA, "r1")
        assert not q.admitted.is_set()
        q.notify_admitted()
        await asyncio.wait_for(q.admitted.wait(), timeout=1.0)
        assert q._admit_exc is None

        q2 = RequestOutputCollector(RequestOutputKind.DELTA, "r2")
        q2._admit_n = 2
        q2._admit_remaining = 2
        q2.notify_admitted()
        assert not q2.admitted.is_set()
        # Early non-error output from child 0 must not wake admitted before child 1 acks.
        q2.put(SimpleNamespace(finished=False))
        assert not q2.admitted.is_set()
        q2.notify_admitted()
        assert q2.admitted.is_set()

        q3 = RequestOutputCollector(RequestOutputKind.DELTA, "r3")
        q3._admit_remaining = 2
        exc = EngineOverloadedError(A.REASON_SHORT)
        q3.put(exc)
        assert q3.admitted.is_set()
        assert q3._admit_exc is exc

    asyncio.run(_run())


def test_output_processor_handles_p26_admitted_and_overload():
    from vllm.exceptions import EngineOverloadedError
    from vllm.outputs import RequestError
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
    from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector

    async def _run():
        proc = object.__new__(OutputProcessor)
        q_ok = RequestOutputCollector(RequestOutputKind.DELTA, "req-ok")
        q_rej = RequestOutputCollector(RequestOutputKind.DELTA, "req-rej")
        finished = []
        proc.request_states = {
            "req-ok": SimpleNamespace(
                request_id="req-ok",
                queue=q_ok,
                is_prefilling=True,
                streaming_input=False,
            ),
            "req-rej": SimpleNamespace(
                request_id="req-rej",
                queue=q_rej,
                is_prefilling=True,
                streaming_input=False,
            ),
        }
        proc._finish_request = lambda rs: finished.append(rs.request_id)

        ack = EngineCoreOutput(
            "req-ok",
            [],
            finish_reason=None,
            error=RequestError(code=A.ADMITTED_CODE, message="", retryable=False),
        )
        rej = EngineCoreOutput(
            "req-rej",
            [],
            finish_reason=None,
            error=RequestError(code=A.REASON_LONG, message="busy", retryable=True),
        )
        eco = EngineCoreOutputs(outputs=[ack, rej])
        out = proc.process_outputs(eco.outputs)
        assert out.request_outputs == []
        # Admitted ack wakes collector without altering prefill state or finishing.
        assert q_ok.admitted.is_set()
        assert q_ok._admit_exc is None
        assert q_ok.output is None
        assert proc.request_states["req-ok"].is_prefilling is True
        assert "req-ok" not in finished
        # Overload wakes collector with EngineOverloadedError and finishes request.
        assert q_rej.admitted.is_set()
        assert isinstance(q_rej._admit_exc, EngineOverloadedError)
        assert q_rej._admit_exc.reason == A.REASON_LONG
        assert "req-rej" in finished

    asyncio.run(_run())


def test_async_llm_start_generate_admit_reject_and_cancel(monkeypatch):
    from vllm.exceptions import EngineOverloadedError
    from vllm.outputs import RequestOutput
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.output_processor import RequestOutputCollector

    monkeypatch.setenv("VLLM_ADMIT_ROLE", "prefill")
    monkeypatch.setenv("VLLM_ADMIT_SHORT_MAX_TOKENS", "28672")

    async def _run():
        aborted = []
        recorded = []
        queues = {}

        class FakeAsyncLLM(AsyncLLM):
            def __init__(self):
                self.vllm_config = SimpleNamespace(kv_transfer_config=None)
                self.log_requests = False

            async def add_request(self, request_id, *args, **kw):
                q = RequestOutputCollector(RequestOutputKind.DELTA, request_id)
                queues[request_id] = q
                return q

            async def abort(self, request_id, internal=False):
                aborted.append((request_id, internal))

            def _record_admission_rejection(self, reason):
                recorded.append(reason)

        llm = FakeAsyncLLM()

        # 1. Admitted before any token output arrives (prefill not blocked)
        async def _send_ack():
            await asyncio.sleep(0.01)
            queues["r-ok"].notify_admitted()

        t = asyncio.create_task(_send_ack())
        gen = await llm.start_generate("p", object(), "r-ok")
        await t
        ro = RequestOutput("r-ok", None, [], None, [], finished=True)
        queues["r-ok"].put(ro)
        items = [x async for x in gen]
        assert items == [ro]
        assert aborted == []

        # 2. Rejected raises EngineOverloadedError, records metric, and aborts
        async def _send_rej():
            await asyncio.sleep(0.01)
            queues["r-rej"].put(EngineOverloadedError(A.REASON_LONG_YIELD))

        t2 = asyncio.create_task(_send_rej())
        with pytest.raises(EngineOverloadedError) as exc_info:
            await llm.start_generate("p", object(), "r-rej")
        await t2
        assert exc_info.value.reason == A.REASON_LONG_YIELD
        assert recorded == [A.REASON_LONG_YIELD]
        assert ("r-rej", True) in aborted

        # 3. Cancelled while awaiting admission aborts cleanly
        task = asyncio.create_task(llm.start_generate("p", object(), "r-cancel"))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ("r-cancel", True) in aborted

    asyncio.run(_run())


def test_retry_after_and_anthropic_stream_headers(monkeypatch):
    from vllm.entrypoints.anthropic.api_router import translate_error_response
    from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.serve.exception_handling.error_response import (
        create_error_response,
    )
    from vllm.entrypoints.serve.exception_handling.handlers.exception import (
        error_response_headers,
    )
    from vllm.exceptions import EngineOverloadedError

    monkeypatch.setenv("VLLM_ADMIT_RETRY_AFTER_SHORT_S", "2")
    monkeypatch.setenv("VLLM_ADMIT_RETRY_AFTER_LONG_S", "15")

    e_short = EngineOverloadedError(A.REASON_SHORT)
    e_long = EngineOverloadedError(A.REASON_LONG_YIELD)
    assert e_short.retry_after == 2
    assert e_long.retry_after == 15

    err_obj = create_error_response(e_long)
    assert error_response_headers(err_obj) == {"Retry-After": "15"}
    resp = translate_error_response(err_obj)
    assert resp.status_code == 429
    assert resp.headers.get("retry-after") == "15"
    assert (
        AnthropicServingMessages.chat_completion_stream_generator
        is not OpenAIServingChat.chat_completion_stream_generator
    )


def test_completion_multiprompt_aborts_started_on_429():
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.exceptions import EngineOverloadedError

    aborted = []
    closed_unstarted = []

    class FakeEngine:
        async def start_generate(self, engine_input, sampling_params, request_id, **kw):
            if request_id.endswith("-1"):
                raise EngineOverloadedError(A.REASON_SHORT)

            async def _never_iterated():
                try:
                    yield None
                finally:
                    closed_unstarted.append(request_id)

            return _never_iterated()

        async def abort(self, request_ids, internal=False):
            if isinstance(request_ids, str):
                aborted.append(request_ids)
            else:
                aborted.extend(request_ids)

    class DummyServing(OpenAIServingCompletion):
        def __init__(self):
            self.engine_client = FakeEngine()
            self.model_config = SimpleNamespace(max_model_len=4096)
            self.default_sampling_params = {}
            self.override_max_tokens = False
            self.renderer = SimpleNamespace(tokenizer=None)
            self.models = SimpleNamespace(model_name=lambda lora: "m")

        async def render_completion_request(self, request):
            return [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3, 4]}]

        def _maybe_get_adapters(self, req):
            return None

        def _log_inputs(self, *args, **kw):
            pass

        def _get_session_id(self, *args, **kw):
            return None

        def _get_priority(self, *args, **kw):
            return 0

        def _get_data_parallel_rank(self, *args, **kw):
            return None

        def _extract_prompt_len(self, inp):
            return len(inp["prompt_token_ids"])

    req = SimpleNamespace(
        model="m",
        prompt=["a", "b"],
        stream=True,
        max_tokens=16,
        truncate_prompt_tokens=None,
        use_beam_search=False,
        to_sampling_params=lambda max_tokens, defaults: object(),
        request_id="multi",
    )

    async def _run():
        srv = DummyServing()
        with pytest.raises(EngineOverloadedError) as exc_info:
            await srv._create_completion(req, raw_request=None)
        assert exc_info.value.reason == A.REASON_SHORT
        # Prompt 0 was submitted and never iterated, so aclose() alone would not
        # run its finally block; abort() must be called explicitly with its ID.
        assert closed_unstarted == []
        assert aborted == ["cmpl-multi-0"]

    asyncio.run(_run())


def test_admitted_stream_aborts_when_never_iterated_aclose_and_gc(monkeypatch):
    import gc

    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.output_processor import RequestOutputCollector

    monkeypatch.setenv("VLLM_ADMIT_ROLE", "prefill")
    monkeypatch.setenv("VLLM_ADMIT_SHORT_MAX_TOKENS", "28672")

    async def _run():
        aborted = []

        class FakeAsyncLLM(AsyncLLM):
            def __init__(self):
                self.vllm_config = SimpleNamespace(kv_transfer_config=None)
                self.log_requests = False

            async def add_request(self, request_id, *args, **kw):
                q = RequestOutputCollector(RequestOutputKind.DELTA, request_id)
                q.notify_admitted()
                return q

            async def abort(self, request_id, internal=False):
                aborted.append((request_id, internal))

        llm = FakeAsyncLLM()

        # 1. Explicit aclose() before first __anext__() aborts immediately.
        gen1 = await llm.start_generate("p", SimpleNamespace(n=1), "r-aclose")
        await gen1.aclose()
        assert ("r-aclose", True) in aborted

        # 2. Dropping un-iterated stream without aclose() aborts via __del__.
        gen2 = await llm.start_generate("p", SimpleNamespace(n=1), "r-gc")
        del gen2
        gc.collect()
        await asyncio.sleep(0.02)
        assert ("r-gc", True) in aborted

    asyncio.run(_run())


def test_dp_retry_routes_around_overloaded_rank(monkeypatch):
    from vllm.exceptions import EngineOverloadedError
    from vllm.outputs import RequestOutput
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.output_processor import RequestOutputCollector

    monkeypatch.setenv("VLLM_ADMIT_ROLE", "prefill")
    monkeypatch.setenv("VLLM_ADMIT_LONG_MAX_INFLIGHT", "1")

    async def _run():
        attempts = []
        aborted = []
        recorded = []

        class FakeDPAsyncLLM(AsyncLLM):
            def __init__(self, busy_ranks):
                self.vllm_config = SimpleNamespace(kv_transfer_config=None)
                self.log_requests = False
                self.busy_ranks = set(busy_ranks)
                self.engine_core = SimpleNamespace(
                    core_engines=[b"e0", b"e1", b"e2", b"e3"],
                    lb_engines=[[1, 1, 0.2], [0, 0, 0.0], [0, 1, 0.1], [2, 0, 0.3]],
                    shutdown=lambda **kw: None,
                )

            async def add_request(self, request_id, *args, data_parallel_rank=None, **kw):
                rank = 0 if data_parallel_rank is None else data_parallel_rank
                attempts.append((request_id, data_parallel_rank, rank))
                q = RequestOutputCollector(RequestOutputKind.DELTA, request_id)
                if rank in self.busy_ranks:
                    q._admit_engine_index = rank
                    q.put(EngineOverloadedError(A.REASON_LONG))
                else:
                    q.notify_admitted()
                    q.put(RequestOutput(request_id, None, [], None, [], finished=True))
                return q

            async def abort(self, request_id, internal=False):
                aborted.append((request_id, internal))

            def _record_admission_rejection(self, reason):
                recorded.append(reason)

        # Rank 0 busy, rank 1 idle -> stream start_generate retries rank 1 and succeeds with 0 recorded 429s.
        llm = FakeDPAsyncLLM(busy_ranks={0})
        gen = await llm.start_generate("p", SimpleNamespace(n=1), "r-stream")
        items = [x async for x in gen]
        assert len(items) == 1
        assert [r for _, _, r in attempts] == [0, 1]
        assert recorded == []

        # Non-streaming generate() also retries onto idle rank 1.
        attempts.clear()
        items2 = [x async for x in llm.generate("p", SimpleNamespace(n=1), "r-nonstream")]
        assert len(items2) == 1
        assert [r for _, _, r in attempts] == [0, 1]
        assert recorded == []

        # All 4 ranks busy -> tries every rank once, records 1 rejection, raises 429.
        attempts.clear()
        llm_full = FakeDPAsyncLLM(busy_ranks={0, 1, 2, 3})
        with pytest.raises(EngineOverloadedError) as exc_info:
            await llm_full.start_generate("p", SimpleNamespace(n=1), "r-full")
        assert exc_info.value.reason == A.REASON_LONG
        assert sorted(r for _, _, r in attempts) == [0, 1, 2, 3]
        assert recorded == [A.REASON_LONG]

    asyncio.run(_run())


def test_responses_full_generator_handles_overload_for_background():
    from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse
    from vllm.exceptions import EngineOverloadedError

    async def _failing_gen():
        raise EngineOverloadedError(A.REASON_LONG)
        yield  # pragma: no cover

    class DummyRespServing(OpenAIServingResponses):
        def __init__(self):
            pass

        async def _initialize_tool_sessions(self, *args, **kw):
            pass

    async def _run():
        srv = DummyRespServing()
        res = await srv.responses_full_generator(
            request=SimpleNamespace(),
            sampling_params=SimpleNamespace(),
            result_generator=_failing_gen(),
            context=SimpleNamespace(),
            model_name="m",
            tokenizer=None,
            request_metadata=None,
        )
        assert isinstance(res, ErrorResponse)
        assert res.error.code == 429

    asyncio.run(_run())
