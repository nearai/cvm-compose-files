"""CPU checks for media-local-paths-opt-in, session-params-validation and token-id-vocab-bound.

Run inside the image with pytest (see test-cpu.sh); it imports the installed, patched package.
The other request-validation patches bring their own upstream unit tests, which test-cpu.sh runs.
"""

import asyncio
import base64
import io
import struct
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

import sglang.srt.multimodal.media_io as media_io

PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
)
NOT_ALLOWED = "Local media files are not allowed"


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
    monkeypatch.delenv(media_io.LOCAL_MEDIA_ENV, raising=False)
    media_io.configure_media_url_security()
    png = tmp_path / "secret.png"
    png.write_bytes(PNG_1X1)
    wav = tmp_path / "secret.wav"
    wav.write_bytes(_wav_bytes())
    mp4 = tmp_path / "secret.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    yield SimpleNamespace(png=str(png), wav=str(wav), mp4=str(mp4))
    media_io.configure_media_url_security()


# --- media-local-paths-opt-in -------------------------------------------------------------------


def test_local_media_is_off_by_default(media_files):
    assert media_io.local_media_allowed() is False


def test_image_file_urls_rejected(media_files):
    with pytest.raises(ValueError, match=NOT_ALLOWED):
        media_io.get_image_bytes("file://" + media_files.png)
    # load_image decodes the stripped path as base64 and names the refusal in that error.
    with pytest.raises(ValueError, match="(?i)local media files are not allowed"):
        media_io.load_image("file://" + media_files.png)


def test_audio_local_paths_rejected(media_files):
    for ref in (media_files.wav, "file://" + media_files.wav):
        with pytest.raises(ValueError, match=NOT_ALLOWED):
            media_io.load_audio(ref)


def test_video_local_paths_rejected(media_files, monkeypatch):
    monkeypatch.setenv("SGLANG_ALLOW_VIDEO_INPUTS", "1")
    with pytest.raises(ValueError, match=NOT_ALLOWED):
        media_io._normalize_video_input("file://" + media_files.mp4)
    # A bare path is not probed: it is decoded as base64 and fails like any bad input.
    for fn in (media_io._normalize_video_input, media_io.get_video_bytes):
        with pytest.raises(ValueError):
            fn(media_files.mp4)


def test_local_paths_are_not_probed_without_opt_in(media_files, monkeypatch):
    def probe(*args, **kwargs):
        raise AssertionError("local path probed")

    monkeypatch.setattr(media_io.os.path, "exists", probe)
    for ref in (media_files.png, media_files.mp4, media_files.mp4 + ".missing"):
        assert media_io.is_local_media_path(ref) is False
    with pytest.raises(ValueError):
        media_io._normalize_video_input(media_files.mp4)
    with pytest.raises(ValueError):
        media_io.get_image_bytes(media_files.png)


def test_mm_cache_identity_does_not_read_local_files(media_files):
    from sglang.srt.multimodal.cache import identity

    for ref in (media_files.png, "file://" + media_files.png):
        with pytest.raises(ValueError, match=NOT_ALLOWED):
            identity._read_media_bytes(ref)


def test_rejection_is_a_client_media_error(media_files):
    # ValueError is what the processors map to a 400 for bad client media.
    assert issubclass(ValueError, media_io.CLIENT_MEDIA_EXCEPTIONS)


def test_inline_media_still_accepted(media_files):
    import pybase64

    b64 = pybase64.b64encode(PNG_1X1).decode()
    assert media_io.get_image_bytes("data:image/png;base64," + b64) == PNG_1X1
    assert media_io.get_image_bytes(b64) == PNG_1X1
    assert media_io.get_image_bytes(PNG_1X1) == PNG_1X1


def test_local_paths_allowed_with_env_opt_in(media_files, monkeypatch):
    monkeypatch.setenv("SGLANG_ALLOW_VIDEO_INPUTS", "1")
    monkeypatch.setenv(media_io.LOCAL_MEDIA_ENV, "1")
    assert media_io.get_image_bytes(media_files.png) == PNG_1X1
    assert media_io.get_image_bytes("file://" + media_files.png) == PNG_1X1
    assert media_io._normalize_video_input("file://" + media_files.mp4) == media_files.mp4
    assert media_io._normalize_video_input(media_files.mp4) == media_files.mp4


def test_local_paths_allowed_with_flag(media_files):
    media_io.configure_media_url_security(allow_local_files=True)
    assert media_io.local_media_allowed() is True
    assert media_io.get_image_bytes(media_files.png) == PNG_1X1


# --- session-params-validation ------------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [{"id": ["a"]}, {"id": {"x": 1}}, {"id": "s", "rid": 3}, {"id": "s", "offset": "abc"},
     {"id": "s", "replace": "yes"}, {"id": "s", "drop_previous_output": 1}],
)
def test_session_params_wrong_types_rejected(fields):
    from sglang.srt.managers.io_struct import SessionParams

    with pytest.raises(TypeError):
        SessionParams(**fields)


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
    tm.is_single_token_read = False
    tm.model_config = SimpleNamespace(
        vocab_size=VOCAB,
        token_id_vocab_size=VOCAB,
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
    tm.async_dynamic_batch_tokenizer = None
    tm.max_req_input_len = 1 << 20
    tm.max_req_len = 1 << 20
    tm.mm_receiver = None
    tm.served_model_name = "test"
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


def _multimodal_request(token_manager, caller_ids, processed_ids, image_token_id=None):
    """A request with caller input_ids and an image; the processor answers with processed_ids."""
    mm_inputs = SimpleNamespace(
        input_ids=processed_ids, token_type_ids=None, mm_items=[], image_data=None
    )
    token_manager.mm_processor = mock.Mock(
        prefer_tokenized_input=False,
        mm_tokens=SimpleNamespace(
            image_token_id=image_token_id, video_token_id=None, audio_token_id=None
        ),
        process_mm_data_async=mock.AsyncMock(return_value=mm_inputs),
    )
    obj = _generate(caller_ids)
    obj.image_data = "data:image/png;base64,"
    return obj


def test_multimodal_caller_ids_out_of_vocab_rejected_before_processor(token_manager):
    obj = _multimodal_request(token_manager, [1, VOCAB + 1], [1, 2])
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        _tokenize_all(token_manager, obj)
    token_manager.mm_processor.process_mm_data_async.assert_not_called()


def test_multimodal_processor_placeholder_ids_accepted(token_manager):
    processed = [1, VOCAB + 7, VOCAB + 7, 2]
    obj = _multimodal_request(token_manager, [1, 2, 3], processed)
    (gen,) = _tokenize_all(token_manager, obj)
    assert list(gen.input_ids) == processed


def test_multimodal_caller_placeholder_id_of_the_model_accepted(token_manager):
    obj = _multimodal_request(token_manager, [1, VOCAB, 2], [1, VOCAB, VOCAB, 2], VOCAB)
    (gen,) = _tokenize_all(token_manager, obj)
    assert list(gen.input_ids) == [1, VOCAB, VOCAB, 2]
    other = _multimodal_request(token_manager, [1, VOCAB + 1, 2], [1, 2], VOCAB)
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        _tokenize_all(token_manager, other)


def test_session_params_of_the_wrong_type_answer_value_error(token_manager):
    obj = _generate([1, 2])
    obj.session_params = {"id": 123}
    with pytest.raises(ValueError, match="Invalid session_params field type"):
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


# --- media loading with the default settings ----------------------------------------------------


@pytest.fixture
def default_settings(monkeypatch):
    """Every opt-in unset, as the image ships."""
    monkeypatch.delenv("SGLANG_ALLOW_LOCAL_MEDIA_PATHS", raising=False)
    monkeypatch.delenv("SGLANG_ALLOW_VIDEO_INPUTS", raising=False)


def _load_mm_data(**media):
    from sglang.srt.multimodal.processors.base_processor import (
        BaseMultimodalProcessor,
        MultimodalSpecialTokens,
    )

    class Processor(BaseMultimodalProcessor):
        async def process_mm_data_async(self, *args, **kwargs):
            raise NotImplementedError

    # load_mm_data needs no model; it is called on an instance without __init__.
    Processor.__abstractmethods__ = frozenset()
    processor = Processor.__new__(Processor)
    processor.skip_tokenizer_init = False
    processor.io_executor = ThreadPoolExecutor(max_workers=1)
    tokens = MultimodalSpecialTokens(image_token="<image>", video_token="<video>", audio_token="<audio>")
    tokens.parse_regex()
    tokens.get_combined_regex()
    prompt = "a " + "".join(f"<{name.split('_')[0]}>" for name in media) + " b"
    return asyncio.run(processor.load_mm_data(prompt, tokens, **media))


def _data_url(mime, payload):
    return f"data:{mime};base64,{base64.b64encode(payload).decode()}"


def test_image_placeholder_and_data_url_load_by_default(default_settings):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), (1, 2, 3)).save(buffer, "PNG")
    output = _load_mm_data(image_data=[_data_url("image/png", buffer.getvalue())])
    assert output.images[0].size == (4, 3)


def test_audio_placeholder_and_data_url_load_by_default(default_settings):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(b"\x00\x00" * 1600)
    output = _load_mm_data(audio_data=[_data_url("audio/wav", buffer.getvalue())])
    assert len(output.audios[0]) == 1600


def test_video_item_is_refused_by_the_loader_by_default(default_settings):
    # A client error whose text carries no reason, so the gate itself is observed.
    with mock.patch.object(
        media_io, "check_video_inputs_allowed", wraps=media_io.check_video_inputs_allowed
    ) as gate:
        with pytest.raises(ValueError, match="loading VIDEO data"):
            _load_mm_data(video_data=[_data_url("video/mp4", b"ftypmp42")])
    gate.assert_called_once()


def test_video_request_is_refused_before_loading_by_default(default_settings):
    """The request-level check, which also covers preprocessed items that skip the loader."""
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    request = SimpleNamespace(image_data=None, audio_data=None, video_data=[{"format": "processor_output"}])
    with mock.patch(
        "sglang.srt.managers.tokenizer_manager.get_mm",
        return_value=SimpleNamespace(limit_mm_data_per_request=None),
    ):
        with pytest.raises(ValueError, match="Video inputs are disabled"):
            TokenizerManager._validate_mm_limits(TokenizerManager.__new__(TokenizerManager), request)
