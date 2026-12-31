"""CPU checks for media inputs, session parameters, caller hashes, token IDs and embedding requests.

Run inside the image with pytest (see test-cpu.sh); it imports the installed, patched package.
The other request-validation patches bring their own upstream unit tests, which test-cpu.sh runs.
"""

import ast
import io
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import sglang.srt.utils.common as common

SRT = Path(common.__file__).resolve().parents[1]
PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
)


def _wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<160h", *([0] * 160)))
    return buf.getvalue()


@pytest.fixture
def media_files(tmp_path, monkeypatch):
    monkeypatch.delenv(common.LOCAL_MEDIA_ENV, raising=False)
    png = tmp_path / "secret.png"
    png.write_bytes(PNG_1X1)
    wav = tmp_path / "secret.wav"
    wav.write_bytes(_wav_bytes())
    mp4 = tmp_path / "secret.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    return SimpleNamespace(png=str(png), wav=str(wav), mp4=str(mp4))


# --- media-local-paths-opt-in -------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["", "file://"])
def test_image_local_paths_rejected(media_files, scheme):
    ref = scheme + media_files.png
    with pytest.raises(ValueError, match="Local file paths"):
        common.get_image_bytes(media_files.png)
    with pytest.raises(ValueError, match="Local file paths"):
        common.load_image(ref)


@pytest.mark.parametrize("scheme", ["", "file://"])
def test_audio_local_paths_rejected(media_files, scheme):
    with pytest.raises(ValueError, match="Local file paths"):
        common.load_audio(scheme + media_files.wav)


@pytest.mark.parametrize(
    "video_enabled, error",
    [("0", "Video inputs are disabled"), ("1", "Local file paths")],
)
def test_video_local_paths_rejected(media_files, monkeypatch, video_enabled, error):
    from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
    from sglang.srt.utils import video_decoder

    monkeypatch.setenv(common.VIDEO_INPUTS_ENV, video_enabled)
    path = media_files.mp4
    estimate = BaseMultimodalProcessor.get_estimated_frames_list
    with (
        mock.patch.object(common.os.path, "exists") as exists,
        mock.patch.object(common.os.path, "isfile") as isfile,
        mock.patch.object(video_decoder, "VideoDecoderWrapper") as decoder,
    ):
        with pytest.raises(ValueError, match=error):
            common.get_video_bytes("file://" + path)
        with pytest.raises(ValueError, match=error):
            common.encode_video(path)
        with pytest.raises(ValueError, match=error):
            estimate(None, ["video:" + path])
        assert estimate(None, [media_files.png]) == [1]
        with pytest.raises(ValueError, match=error):
            common._normalize_video_input("file://" + path)
        # With video enabled a bare path falls through to base64 decoding.
        for fn in (common._normalize_video_input, common.get_video_bytes):
            with pytest.raises(ValueError):
                fn(path)
        exists.assert_not_called()
        isfile.assert_not_called()
        decoder.assert_not_called()
    if video_enabled == "1":
        assert common.get_video_bytes(b"video") == b"video"


def test_local_paths_are_not_probed_without_opt_in(media_files, monkeypatch):
    from sglang.srt.multimodal.cache import identity

    def probe(*args, **kwargs):
        raise AssertionError("local path probed")

    monkeypatch.setattr(common.os.path, "isfile", probe)
    monkeypatch.setattr(identity.Path, "is_file", probe)
    for missing in (False, True):
        mp4 = media_files.mp4 + (".missing" if missing else "")
        png = "secret.png" if missing else media_files.png
        with pytest.raises(ValueError):
            common._normalize_video_input(mp4)
        with pytest.raises(ValueError):
            identity._read_media_bytes(png)


def test_mm_cache_identity_does_not_read_local_files(media_files):
    from sglang.srt.multimodal.cache import identity

    for ref in (media_files.png, "file://" + media_files.png):
        with pytest.raises(ValueError, match="Local file paths"):
            identity._read_media_bytes(ref)


def test_rejection_is_a_client_media_error(media_files):
    # ValueError is what the processors map to a 400 for bad client media.
    assert issubclass(ValueError, common.CLIENT_MEDIA_EXCEPTIONS)


def test_inline_media_still_accepted(media_files):
    import pybase64

    b64 = pybase64.b64encode(PNG_1X1).decode()
    assert common.get_image_bytes("data:image/png;base64," + b64) == PNG_1X1
    assert common.get_image_bytes(b64) == PNG_1X1
    assert common.get_image_bytes(PNG_1X1) == PNG_1X1


def test_local_paths_allowed_with_opt_in(media_files, monkeypatch):
    monkeypatch.setenv(common.LOCAL_MEDIA_ENV, "1")
    monkeypatch.setenv(common.VIDEO_INPUTS_ENV, "1")
    assert common.get_image_bytes(media_files.png) == PNG_1X1
    assert common._normalize_video_input("file://" + media_files.mp4) == media_files.mp4
    assert common._normalize_video_input(media_files.mp4) == media_files.mp4


def test_video_disabled_before_normalization_and_decoding(monkeypatch):
    from sglang.srt.utils import video_decoder

    assert not common.video_inputs_allowed()
    with pytest.raises(ValueError, match=r"^Video inputs are disabled on this server\.$"):
        common._normalize_video_input(b"video")
    normalize = mock.Mock()
    decode = mock.Mock()
    monkeypatch.setattr(common, "_normalize_video_input", normalize)
    monkeypatch.setattr(video_decoder, "_BACKEND", "torchcodec")
    monkeypatch.setattr(video_decoder, "VideoDecoder", decode, raising=False)
    for load in (
        common.get_video_bytes,
        common.load_video,
        video_decoder.VideoDecoderWrapper,
    ):
        with pytest.raises(ValueError, match=r"^Video inputs are disabled on this server\.$"):
            load(b"video")
    normalize.assert_not_called()
    decode.assert_not_called()


@pytest.mark.parametrize("lazy", [False, True])
def test_image_decode_error_redacts_object_repr(monkeypatch, lazy):
    error = OSError("cannot decode <Buffer object at 0xAbCd>")
    image = mock.Mock()
    image.load.side_effect = error
    open_image = mock.Mock(return_value=image, side_effect=None if lazy else error)
    monkeypatch.setattr(common.Image, "open", open_image)
    with pytest.raises(ValueError) as exc:
        common._load_image(b"image", gpu_image_decode=False)
    assert str(exc.value) == "Could not decode image: cannot decode <object>"


# --- session-params-validation ------------------------------------------------------------------


def _session_with_turns():
    from sglang.srt.session.session_controller import Session, SessionReqNode

    session = Session(capacity_of_str_len=1 << 16)
    reqs = {}
    parent = None
    for rid in ("t1", "t2", "t3"):
        req = SimpleNamespace(rid=rid, finished_reason=None, to_finish=None)
        node = SessionReqNode(req, parent)
        session.req_nodes[rid] = node
        reqs[rid] = req
        parent = node
    sibling = SimpleNamespace(rid="t2b", finished_reason=None, to_finish=None)
    session.req_nodes["t2b"] = SessionReqNode(sibling, session.req_nodes["t1"])
    reqs["t2b"] = sibling
    return session, reqs


def test_session_replace_without_rid_clears_every_turn():
    from sglang.srt.managers.io_struct import SessionParams

    session, reqs = _session_with_turns()
    made = {}

    def factory(**kwargs):
        new = mock.MagicMock(rid=kwargs["rid"])
        made["req"] = new
        return new

    req = mock.MagicMock()
    req.rid = "t4"
    req.input_ids = [1, 2, 3]
    req.session_params = SessionParams(id=session.session_id, replace=True)
    new_req = session.create_req(req, tokenizer=None, vocab_size=32, req_factory=factory)

    assert new_req is made["req"]
    new_req.set_finish_with_abort.assert_not_called()
    # Every earlier turn is aborted and gone; only the new turn is left.
    assert list(session.req_nodes) == ["t4"]
    assert all(r.to_finish is not None for r in reqs.values())


@pytest.mark.parametrize(
    "fields",
    [{"id": ["a"]}, {"id": {"x": 1}}, {"id": "s", "rid": 3}, {"id": "s", "offset": "abc"},
     {"id": "s", "replace": "yes"}, {"id": "s", "drop_previous_output": 1}],
)
def test_session_params_wrong_types_rejected(fields):
    from sglang.srt.managers.io_struct import SessionParams

    with pytest.raises(TypeError):
        SessionParams(**fields)


# --- caller-mm-hashes-opt-in --------------------------------------------------------------------


def test_caller_mm_hashes_need_opt_in():
    src = (SRT / "managers/tokenizer_manager.py").read_text()
    tree = ast.parse(src)
    gate = set_hash = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == "SGLANG_TRUST_CALLER_MM_HASHES":
            gate = node.lineno if gate is None else min(gate, node.lineno)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "set_hash"
        ):
            set_hash = node.lineno
    assert gate is not None, "mm_hashes opt-in gate missing"
    assert set_hash is not None and gate < set_hash
    # The gate drops the caller's hashes before they can reach set_hash.
    window = src.splitlines()[gate - 1 : set_hash]
    assert any("caller_mm_hashes = None" in line for line in window)


@pytest.mark.parametrize("trusted", [False, True])
def test_preprocessed_item_hashes_need_opt_in(monkeypatch, trusted):
    import torch

    from sglang.srt.managers.schedule_batch import Modality
    from sglang.srt.multimodal.processors import base_processor as bp

    if trusted:
        monkeypatch.setenv("SGLANG_TRUST_CALLER_MM_HASHES", "1")
    else:
        monkeypatch.delenv("SGLANG_TRUST_CALLER_MM_HASHES", raising=False)
    fake = SimpleNamespace(
        ATTR_NAME_TO_MODALITY={"pixel_values": Modality.IMAGE},
        FEATURE_NAMES=["pixel_values"],
    )
    data = {
        "format": "processor_output",
        "pixel_values": torch.zeros(1, 3),
        "hash": 1234,
        "pad_value": 5678,
    }
    (item,) = bp.BaseMultimodalProcessor.collect_mm_items_from_processor_output(fake, data)
    assert item.hash == (1234 if trusted else None)
    assert item.pad_value == (5678 if trusted else None)
    # precomputed_embedding items take their hash through the same gate.
    assert bp._trusted_caller_hash(1234) == (1234 if trusted else None)
    src = Path(bp.__file__).read_text()
    assert 'hash=_trusted_caller_hash(dict_item.pop("hash", None))' in src


# --- token-id-vocab-bound ----------------------------------------------------------------------

VOCAB = 100
OUT_OF_VOCAB = [[VOCAB], [1, VOCAB + 900, 2], [-1], [3, -7]]
NOT_INT64 = [[2**63], [1, 2**63 + 5], [-(2**63) - 1], [1, 2.5]]
IN_VOCAB = [[0], [VOCAB - 1], [0, 50, VOCAB - 1]]


@pytest.fixture
def token_manager():
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.server_args import ServerArgs

    reset_context()
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.context_len = 1 << 20
    tm.num_reserved_tokens = 0
    tm.allow_auto_truncate = False
    tm.validate_total_tokens = False
    tm.is_generation = True
    tm.model_config = SimpleNamespace(
        vocab_size=VOCAB,
        joint_head_config=None,
        pointer_head=None,
        hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
    )
    tm.preferred_sampling_params = None
    tm.sampling_params_class = SamplingParams
    tm.tokenizer = None
    tm.mm_processor = None
    tm.fake_bootstrap_room_counter = 0
    tm.rid_to_state = {}
    yield tm
    reset_context()


async def _tokenize_items(tm, obj):
    """What generate_request does per request: split a batch, tokenize each item."""
    from sglang.srt.observability.req_time_stats import APIServerReqTimeStats

    obj.normalize_batch_and_arguments()
    items = [obj] if obj.is_single else [obj[i] for i in range(obj.batch_size)]
    for item in items:
        tm.rid_to_state[item.rid] = SimpleNamespace(time_stats=APIServerReqTimeStats())
    return [await tm._tokenize_one_request(item) for item in items]


def _tokenize_all(tm, obj):
    import asyncio

    return asyncio.run(_tokenize_items(tm, obj))


def _generate(ids):
    from sglang.srt.managers.io_struct import GenerateReqInput

    return GenerateReqInput(input_ids=ids, sampling_params={"max_new_tokens": 1})


def _embed(ids):
    from sglang.srt.managers.io_struct import EmbeddingReqInput

    return EmbeddingReqInput(input_ids=ids)


def test_generation_model_rejects_embeddings_before_mm_processing(token_manager):
    process = mock.AsyncMock(side_effect=AssertionError("processor ran"))
    token_manager.mm_processor = mock.Mock(process_mm_data_async=process)
    obj = _embed([1])
    obj.image_data = "data:image/png;base64,"
    with pytest.raises(ValueError, match="does not appear to be an embedding model"):
        _tokenize_all(token_manager, obj)
    process.assert_not_called()


def test_embeddings_answer_400_before_conversion():
    import asyncio

    from sglang.srt.entrypoints.openai.protocol import EmbeddingRequest
    from sglang.srt.entrypoints.openai.serving_embedding import OpenAIServingEmbedding

    tm = mock.Mock(is_generation=True)
    tm.request_logger.log_requests = False
    serving = OpenAIServingEmbedding(tm, mock.Mock())
    req = EmbeddingRequest(input=[{"image": "data:image/png;base64,"}])
    with mock.patch.object(serving, "_convert_to_internal_request") as convert:
        resp = asyncio.run(serving.handle_request(req, None))
    assert resp.status_code == 400
    assert b"does not appear to be an embedding model" in resp.body
    convert.assert_not_called()
    tm.is_generation = False
    assert serving._validate_request(req) is None


def test_mm_limits_skip_only_none_entries(token_manager):
    limits = SimpleNamespace(limit_mm_data_per_request={"video": 0, "image": 1})
    obj = _embed([1])
    obj.video_data = [None, None]
    obj.image_data = [None, "image"]
    with mock.patch("sglang.srt.managers.tokenizer_manager.get_mm", return_value=limits):
        token_manager._validate_mm_limits(obj)
        obj.image_data = ["", None, "image"]
        with pytest.raises(ValueError, match="Image count 2 exceeds limit 1"):
            token_manager._validate_mm_limits(obj)
        obj.video_data = [None, "video"]
        with pytest.raises(ValueError, match="Video count 1 exceeds limit 0"):
            token_manager._validate_mm_limits(obj)


@pytest.mark.parametrize("ids", OUT_OF_VOCAB)
@pytest.mark.parametrize("batched", [False, True])
def test_out_of_vocab_token_ids_rejected(token_manager, ids, batched):
    obj = _generate([[1, 2], ids] if batched else ids)
    with pytest.raises(ValueError, match=r"out-of-vocabulary token id; valid range is \[0, 100\)"):
        _tokenize_all(token_manager, obj)


@pytest.mark.parametrize("ids", NOT_INT64)
@pytest.mark.parametrize("batched", [False, True])
def test_token_ids_outside_int64_rejected(token_manager, ids, batched):
    obj = _generate([[1, 2], ids] if batched else ids)
    with pytest.raises(ValueError, match="64-bit integers"):
        _tokenize_all(token_manager, obj)


@pytest.mark.parametrize("ids", OUT_OF_VOCAB + NOT_INT64)
def test_embedding_token_ids_rejected(token_manager, ids):
    token_manager.is_generation = False
    with pytest.raises(ValueError, match="out-of-vocabulary|64-bit integers"):
        _tokenize_all(token_manager, _embed(ids))


@pytest.mark.parametrize("ids", IN_VOCAB)
def test_in_vocab_token_ids_accepted(token_manager, ids):
    (gen,) = _tokenize_all(token_manager, _generate(list(ids)))
    assert list(gen.input_ids) == ids
    batch = _tokenize_all(token_manager, _generate([list(ids), [1, 2]]))
    assert [list(t.input_ids) for t in batch] == [ids, [1, 2]]
    token_manager.is_generation = False
    (emb,) = _tokenize_all(token_manager, _embed(list(ids)))
    assert list(emb.input_ids) == ids


def test_long_prompt_checked_in_one_pass(token_manager):
    ids = [i % VOCAB for i in range(200_000)]
    (gen,) = _tokenize_all(token_manager, _generate(list(ids)))
    assert len(gen.input_ids) == len(ids)
    ids[123_456] = VOCAB
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        _tokenize_all(token_manager, _generate(ids))


def test_multimodal_caller_ids_checked_before_processor(token_manager):
    token_manager.mm_processor = mock.Mock(
        process_mm_data_async=mock.AsyncMock(side_effect=AssertionError("processor ran"))
    )
    obj = _generate([1, 2**63])
    obj.image_data = "data:image/png;base64,"
    with pytest.raises(ValueError, match="64-bit integers"):
        _tokenize_all(token_manager, obj)


@pytest.mark.parametrize("prompt", [[VOCAB], [-1], [2**63], [[1, 2], [3, VOCAB]]])
@pytest.mark.parametrize("stream", [False, True])
def test_completions_token_prompt_answers_400(token_manager, prompt, stream):
    import asyncio

    from fastapi import Request

    from sglang.srt.entrypoints.openai.protocol import CompletionRequest, ErrorResponse
    from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion

    async def generate_request(obj, request=None):
        await _tokenize_items(token_manager, obj)
        yield {"text": "", "meta_info": {}}

    tm = mock.Mock()
    tm.model_config = SimpleNamespace(is_multimodal=False, vocab_size=VOCAB)
    tm.request_logger = SimpleNamespace(log_requests=False, log_requests_level=0)
    tm.generate_request = generate_request
    template = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format=None,
        completion_template_name=None,
        jinja_template_may_reorder_tool_results=False,
    )
    serving = OpenAIServingCompletion(tm, template)
    req = CompletionRequest(model="x", prompt=prompt, max_tokens=1, stream=stream)
    raw = mock.Mock(spec=Request)
    raw.headers = {}
    resp = asyncio.run(serving.handle_request(req, raw))
    assert resp.status_code == 400
    body = resp.body.decode()
    assert "out-of-vocabulary" in body or "64-bit integers" in body


@pytest.mark.parametrize(
    "payload",
    [
        b"\x00\x00\x00\x18ftypqt  \x00\x00\x00\x00",
        b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00",
        b"RIFF\x10\x00\x00\x00AVI \x00\x00\x00\x00",
        b"\x1a\x45\xdf\xa3\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        b"#!AMR\n\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    ],
)
def test_audio_container_helpers_disabled_by_default(payload):
    from sglang.srt.multimodal import audio_from_video

    assert not common.video_inputs_allowed()
    with pytest.raises(ValueError, match=r"^Video inputs are disabled on this server\.$"):
        audio_from_video.decode_audio_container(payload, target_sr=16000, mono=True)
    with pytest.raises(ValueError, match=r"^Video inputs are disabled on this server\.$"):
        audio_from_video.extract_audio_from_video_bytes(payload)
    with pytest.raises(ValueError, match=r"^Video inputs are disabled on this server\.$"):
        common.load_audio(payload, sr=16000, mono=True)


def test_mm_limits_reject_video_without_opt_in(token_manager, monkeypatch):
    for cfg in (None, {}, {"image": 4}, {"video": 2}):
        limits = SimpleNamespace(limit_mm_data_per_request=cfg)
        obj = _generate([1])
        obj.video_data = [None, None]
        with mock.patch("sglang.srt.managers.tokenizer_manager.get_mm", return_value=limits):
            token_manager._validate_mm_limits(obj)
            obj.video_data = "data:video/mp4;base64,AAAA"
            with pytest.raises(ValueError, match=r"^Video inputs are disabled on this server\.$"):
                token_manager._validate_mm_limits(obj)
    monkeypatch.setenv(common.VIDEO_INPUTS_ENV, "1")
    limits = SimpleNamespace(limit_mm_data_per_request={"video": 2})
    obj = _generate([1])
    obj.video_data = ["data:video/mp4;base64,AAAA"]
    with mock.patch("sglang.srt.managers.tokenizer_manager.get_mm", return_value=limits):
        token_manager._validate_mm_limits(obj)


def test_additional_video_helpers_require_opt_in():
    import sglang.utils as sglang_utils
    from sglang.srt.multimodal.processors.dots_note_omni_video_core.preprocess import (
        _make_video_decoder,
    )
    from sglang.srt.multimodal.processors.moss_vl import MossVLImageProcessor

    with pytest.raises(ValueError, match=r"^Video inputs are disabled on this server\.$"):
        sglang_utils.encode_video_base64("sample.mp4")
    with pytest.raises(ValueError, match=r"^Video inputs are disabled on this server\.$"):
        _make_video_decoder(b"video")
    with pytest.raises(ValueError, match=r"^Video inputs are disabled on this server\.$"):
        MossVLImageProcessor._normalize_video_string(mock.Mock(), "data:video/mp4;base64,AAAA")


def test_has_registered_transcription_adapter():
    from sglang.srt.entrypoints.openai.transcription_adapters.base import has_registered_adapter
    import sglang.srt.entrypoints.openai.transcription_adapters

    assert has_registered_adapter(["WhisperForConditionalGeneration"])
    assert has_registered_adapter(["Qwen3ASRForConditionalGeneration"])
    assert not has_registered_adapter(["Qwen3_5MoeForConditionalGeneration"])
    assert not has_registered_adapter(["LlamaForCausalLM"])
    assert not has_registered_adapter([])
    assert not has_registered_adapter(None)


@pytest.mark.parametrize(
    "architectures, mm_limits, expected_text",
    [
        (["Qwen3_5MoeForConditionalGeneration"], None, "does not support audio transcription"),
        (["LlamaForCausalLM"], {"audio": 1}, "does not support audio transcription"),
        (["WhisperForConditionalGeneration"], {"audio": 0}, "Audio count 1 exceeds limit 0"),
    ],
)
def test_transcription_rejected_before_duration_probe(architectures, mm_limits, expected_text):
    import asyncio

    from sglang.srt.entrypoints.openai.serving_transcription import OpenAIServingTranscription

    tm = mock.Mock()
    tm.model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=architectures))
    tm.request_logger = SimpleNamespace(log_requests=False, log_requests_level=0)
    tm.server_args = SimpleNamespace()
    serving_cfg = SimpleNamespace(asr_max_concurrent_sessions=4)
    mm_cfg = SimpleNamespace(limit_mm_data_per_request=mm_limits)
    with mock.patch(
        "sglang.srt.entrypoints.openai.serving_transcription.get_serving",
        return_value=serving_cfg,
    ):
        serving = OpenAIServingTranscription(tm)
    probe = mock.Mock(side_effect=AssertionError("audio duration probed"))
    ws = mock.Mock()
    reject_ws = mock.AsyncMock()
    with (
        mock.patch.object(serving, "_get_audio_duration", probe),
        mock.patch(
            "sglang.srt.entrypoints.openai.serving_transcription.get_mm",
            return_value=mm_cfg,
        ),
        mock.patch(
            "sglang.srt.entrypoints.openai.serving_transcription._reject_before_session",
            reject_ws,
        ),
    ):
        resp = asyncio.run(
            serving.create_transcription(
                audio_data=b"\x00\x00\x00\x18ftypqt  \x00\x00\x00\x00",
                model="m",
                language=None,
                response_format="json",
                temperature=0.0,
                stream=False,
                raw_request=mock.Mock(),
            )
        )
        asyncio.run(serving.handle_websocket(ws))
    assert resp.status_code == 400
    assert expected_text in resp.body.decode()
    probe.assert_not_called()
    reject_ws.assert_awaited_once()
    assert reject_ws.await_args.args[1] == "not_supported"


def test_transcription_route_rejects_before_reading_upload():
    import asyncio

    from sglang.srt.entrypoints.http_server import openai_v1_audio_transcriptions

    class _UnreadFile:
        size = 16

        async def read(self, size=-1):
            raise AssertionError("upload read")

    for supports, mm_limits in ((False, None), (True, {"audio": 0})):
        serving = mock.Mock(_supports_transcription=supports)
        serving.create_transcription = mock.AsyncMock()
        raw_request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(openai_serving_transcription=serving))
        )
        mm_cfg = SimpleNamespace(
            audio_transcription_max_file_size_mb=25,
            limit_mm_data_per_request=mm_limits,
        )
        with mock.patch("sglang.srt.entrypoints.http_server.get_mm", return_value=mm_cfg):
            resp = asyncio.run(
                openai_v1_audio_transcriptions(
                    raw_request=raw_request,
                    file=_UnreadFile(),
                    response_format="json",
                )
            )
        assert resp.status_code == 400
        serving.create_transcription.assert_not_awaited()


def test_transcription_route_asgi_rejects_before_receive():
    import asyncio

    from sglang.srt.entrypoints import http_server

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/audio/transcriptions",
        "raw_path": b"/v1/audio/transcriptions",
        "query_string": b"",
        "headers": [
            (b"content-type", b"multipart/form-data; boundary=----boundary"),
            (b"content-length", b"999999"),
        ],
    }
    had_attr = hasattr(http_server.app.state, "openai_serving_transcription")
    prev = getattr(http_server.app.state, "openai_serving_transcription", None)
    try:
        for supports, mm_limits, expected in (
            (False, None, "does not support audio transcription"),
            (True, {"audio": 0}, "exceeds limit 0"),
        ):
            serving = mock.Mock(_supports_transcription=supports)
            serving.create_transcription = mock.AsyncMock()
            http_server.app.state.openai_serving_transcription = serving
            mm_cfg = SimpleNamespace(
                audio_transcription_max_file_size_mb=25,
                limit_mm_data_per_request=mm_limits,
            )
            messages = []

            async def receive():
                raise AssertionError("ASGI receive called before transcription gate")

            async def send(message):
                messages.append(message)

            with mock.patch("sglang.srt.entrypoints.http_server.get_mm", return_value=mm_cfg):
                asyncio.run(http_server.app(scope, receive, send))

            start = next(m for m in messages if m["type"] == "http.response.start")
            body = b"".join(
                m.get("body", b"") for m in messages if m["type"] == "http.response.body"
            )
            assert start["status"] == 400
            assert expected in body.decode()
            serving.create_transcription.assert_not_awaited()
    finally:
        if had_attr:
            http_server.app.state.openai_serving_transcription = prev
        elif hasattr(http_server.app.state, "openai_serving_transcription"):
            delattr(http_server.app.state, "openai_serving_transcription")
