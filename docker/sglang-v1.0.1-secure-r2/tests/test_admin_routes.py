"""Weight, LoRA, memory and profiling routes answer 403 on a server started without an admin key.

Both HTTP servers are checked in process: the language-model app (sglang.srt) and the
sglang-diffusion app (sglang.multimodal_gen). Neither server is started: a refused request never
reaches its handler.
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app
from sglang.srt.entrypoints import http_server
from sglang.srt.utils.auth import undeclared_routes

API_KEY = "api-" + "k" * 8
ADMIN_KEY = "admin-" + "k" * 8

ENGINE_ROUTES = (
    "/init_weights_send_group_for_remote_instance",
    "/send_weights_to_remote_instance",
    "/init_weights_update_group",
    "/destroy_weights_update_group",
    "/update_weights_from_distributed",
    "/get_weights_by_name",
    "/update_weights_from_disk",
    "/update_weights_from_tensor",
    "/update_weights_from_ipc",
    "/load_lora_adapter",
    "/load_lora_adapter_from_tensors",
    "/unload_lora_adapter",
    "/release_memory_occupation",
    "/resume_memory_occupation",
    "/start_profile",
    "/stop_profile",
    "/configure_logging",
    "/set_internal_state",
)

DIFFUSION_ROUTES = (
    "/update_weights_from_disk",
    "/update_weights_from_tensor",
    "/update_weights_from_tensor_checker",
    "/get_weights_checksum",
    "/v1/set_lora",
    "/v1/merge_lora_weights",
    "/v1/unmerge_lora_weights",
    "/release_memory_occupation",
    "/resume_memory_occupation",
    "/start_profile",
    "/stop_profile",
)


def _bearer(key):
    return {"Authorization": f"Bearer {key}"}


def _route_paths(app):
    from sglang.srt.utils.auth import _iter_leaf_routes

    return {prefix + route.path for prefix, route in _iter_leaf_routes(app.router.routes)}


@pytest.fixture(params=[None, API_KEY], ids=["no-api-key", "with-api-key"])
def api_key(request):
    return request.param


@pytest.fixture
def engine(monkeypatch, api_key):
    serving = SimpleNamespace(api_key=api_key, admin_api_key=None)
    monkeypatch.setattr(http_server, "get_serving", lambda: serving)
    return TestClient(http_server.app, raise_server_exceptions=False), serving


def _diffusion_app(api_key=None, admin_api_key=None):
    args = SimpleNamespace(
        enable_metrics=False,
        media_gateway_key_file=None,
        api_key=api_key,
        admin_api_key=admin_api_key,
        pipeline_config=SimpleNamespace(
            supports_action_endpoint=lambda: True,
            supports_openpi_endpoint=lambda: True,
        ),
    )
    return create_app(args)


@pytest.mark.parametrize("path", ENGINE_ROUTES)
def test_engine_route_is_served_and_refused_without_admin_key(engine, api_key, path):
    client, _ = engine
    assert path in _route_paths(http_server.app)
    headers = _bearer(api_key) if api_key else {}
    assert client.post(path, json={}, headers=headers).status_code == 403


def test_engine_admin_route_refuses_a_wrong_key(engine, api_key):
    client, serving = engine
    serving.admin_api_key = ADMIN_KEY
    path = "/update_weights_from_disk"
    assert client.post(path, json={}, headers=_bearer("wrong")).status_code == 401
    assert client.post(path, json={}, headers=_bearer(ADMIN_KEY)).status_code not in (401, 403)


@pytest.mark.parametrize("path", DIFFUSION_ROUTES)
def test_diffusion_route_is_served_and_refused_without_admin_key(api_key, path):
    app = _diffusion_app(api_key=api_key)
    assert path in _route_paths(app)
    client = TestClient(app, raise_server_exceptions=False)
    headers = _bearer(api_key) if api_key else {}
    assert client.post(path, json={}, headers=headers).status_code == 403


# A route missing from utils/auth_levels.json is served as NORMAL, so none may be missing.
@pytest.mark.parametrize("app", ["engine", "diffusion"])
def test_every_route_declares_its_level(app):
    assert undeclared_routes(http_server.app if app == "engine" else _diffusion_app()) == []


def test_diffusion_request_lora_paths_are_off_by_default():
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    assert ServerArgs.__dataclass_fields__["allow_request_lora_paths"].default is False


# The transcription gate answers before multipart parsing, and only after the key check.
@pytest.mark.parametrize("credential,status", [(None, 401), ("wrong", 401), (API_KEY, 400)])
def test_disabled_transcription_is_checked_after_the_api_key(monkeypatch, credential, status):
    monkeypatch.setattr(http_server, "get_serving", lambda: SimpleNamespace(api_key=API_KEY, admin_api_key=None))
    monkeypatch.setattr(http_server, "get_mm", lambda: SimpleNamespace(limit_mm_data_per_request={"audio": 0}))
    monkeypatch.setattr(
        http_server.app.state, "openai_serving_transcription", None, raising=False
    )
    parsed = []
    monkeypatch.setattr("starlette.requests.Request.form", lambda self, **kwargs: parsed.append(True))
    client = TestClient(http_server.app, raise_server_exceptions=False)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"RIFF", "audio/wav")},
        headers=_bearer(credential) if credential else {},
    )

    assert response.status_code == status
    assert parsed == []
