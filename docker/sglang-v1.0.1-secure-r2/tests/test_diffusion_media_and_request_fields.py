"""CPU checks of sglang-diffusion (multimodal_gen) media and request-field rules: the media URL
and local-file policy, operator-only request fields, the video opt-in, stored upload names and the
request summary log.

Run inside the built image with pytest. No GPU and no network are needed: DNS answers are stubbed.
"""

import asyncio
import os
import secrets
import socket
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from sglang.multimodal_gen.runtime.entrypoints.openai import utils
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils import vision
from sglang.srt.multimodal import media_io

PUBLIC_IP = "1.1.1.1"


def v4(*octets: int) -> str:
    """Dotted IPv4 text; the special-range test addresses below are written as octets."""
    return ".".join(map(str, octets))


FAKE_DNS = {
    "public.example.com": PUBLIC_IP,
    "private.example.com": v4(172, 31, 250, 3),
    "metadata.example.com": v4(169, 254, 169, 254),
    "v6loop.example.com": "::1",
    "mixed.example.com": [PUBLIC_IP, v4(172, 31, 250, 5)],
}


@pytest.fixture(autouse=True)
def fake_dns(monkeypatch):
    real = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):
        if host in FAKE_DNS:
            ips = FAKE_DNS[host]
            return [
                (socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))
                for ip in ([ips] if isinstance(ips, str) else ips)
            ]
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


# --- media URL and local file policy ----------------------------------------


@pytest.mark.parametrize("host", ["private", "metadata", "v6loop", "mixed"])
def test_non_public_media_hosts_are_refused(host):
    with pytest.raises(ValueError):
        media_io.approved_media_addresses(f"{host}.example.com")


def test_public_media_host_is_accepted():
    assert media_io.approved_media_addresses("public.example.com")


@pytest.mark.parametrize("value", ["file:///etc/passwd", "concat:a|b", "ftp://public.example.com/a"])
def test_other_media_schemes_are_refused(value):
    with pytest.raises(HTTPException):
        utils._validate_remote_media_value("image_path", value)


def test_local_and_private_media_are_off_by_default():
    fields = ServerArgs.__dataclass_fields__
    assert fields["allow_local_media_files"].default is False
    assert fields["allow_private_media_hosts"].default is False


def test_client_local_paths_are_refused_by_default(tmp_path):
    path = tmp_path / "secret.png"
    path.write_bytes(b"x")
    with pytest.raises(ValueError):
        media_io.read_local_media_file(str(path))


@pytest.mark.parametrize("field", ["video_path", "video_url", "pose_video_path"])
def test_video_fields_are_refused_without_opt_in(monkeypatch, field):
    monkeypatch.delenv(media_io.VIDEO_INPUTS_ENV, raising=False)
    with pytest.raises(HTTPException) as exc:
        utils._reject_video_fields({field: "https://public.example.com/a.mp4"})
    assert exc.value.status_code == 400
    monkeypatch.setenv(media_io.VIDEO_INPUTS_ENV, "1")
    utils._reject_video_fields({field: "https://public.example.com/a.mp4"})


# --- operator-only request fields --------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("perf_dump_path", "/root/.bashrc"),
        ("profile", True),
        ("profile_all_stages", True),
        ("upscaling_model_path", "org/other-repo:model.pth"),
        ("frame_interpolation_model_path", "org/other-repo"),
    ],
)
def test_operator_only_fields_are_rejected(monkeypatch, field, value):
    monkeypatch.delenv("SGLANG_DIFFUSION_ALLOW_REQUEST_DEBUG_FIELDS", raising=False)
    monkeypatch.setattr(utils, "get_global_server_args", lambda: SimpleNamespace())
    with pytest.raises(HTTPException) as exc:
        utils.build_sampling_params("rid", prompt="p", **{field: value})
    assert exc.value.status_code == 400 and field in exc.value.detail


def test_default_values_pass_and_profile_only_fields_are_dropped(monkeypatch):
    monkeypatch.delenv("SGLANG_DIFFUSION_ALLOW_REQUEST_DEBUG_FIELDS", raising=False)
    kwargs = dict(perf_dump_path=None, profile=False, profile_all_stages=False,
                  upscaling_model_path=None, num_profiled_timesteps=3)
    utils._reject_operator_only_fields(kwargs)
    assert "num_profiled_timesteps" not in kwargs


def test_debug_fields_env_opt_in(monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_ALLOW_REQUEST_DEBUG_FIELDS", "1")
    kwargs = dict(perf_dump_path="/tmp/p.json", profile=True, num_profiled_timesteps=3)
    utils._reject_operator_only_fields(kwargs)
    assert kwargs["num_profiled_timesteps"] == 3


# --- upload-names-by-request-id ----------------------------------------------------

CLIENT_STEM = "client-chosen-stem"


def _png_bytes():
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (3, 2)).save(buf, format="PNG")
    return buf.getvalue()


class _Upload:
    def __init__(self, filename, content):
        self.filename = filename
        self._content = content

    async def read(self):
        return self._content


@pytest.fixture
def local_media(monkeypatch):
    # Loading a saved file back needs the local-path opt-in because the tests run outside a server.
    monkeypatch.setenv("SGLANG_ALLOW_LOCAL_MEDIA_PATHS", "1")


def _stored_path(root, request_id, idx, filename):
    # Mirrors the image-edit route: `<request id>_<index>_<sanitized name>`.
    safe_name = utils.sanitize_upload_filename(filename, f"image_{idx}")
    return os.path.join(root, f"{request_id}_{idx}_{safe_name}")


@pytest.mark.parametrize(
    "client_name",
    [
        f"{CLIENT_STEM}.png",
        f"../../{CLIENT_STEM}.png",
        f"C:\\dir\\{CLIENT_STEM}.png",
        f"{CLIENT_STEM}.unknown-{CLIENT_STEM}",
        f"{CLIENT_STEM}.png.{CLIENT_STEM}",
        CLIENT_STEM,
    ],
)
def test_stored_upload_path_carries_no_part_of_the_client_name(local_media, tmp_path, client_name):
    root = str(tmp_path / "uploads")
    target = _stored_path(root, "req123", 0, client_name)
    saved = asyncio.run(utils.save_image_to_path(_Upload(client_name, _png_bytes()), target, uploads_root=root))
    assert os.path.isfile(saved)
    assert CLIENT_STEM not in saved
    assert os.path.basename(saved).startswith("req123_0_image_0")
    assert vision.load_image(saved).size == (3, 2)


@pytest.mark.parametrize(
    "client_name,suffix",
    [
        ("a.png", ".png"),
        ("a.PNG", ".png"),
        ("a.jpg", ".jpg"),
        ("a.JPEG", ".jpeg"),
        ("a.webp", ".webp"),
        ("a.gif", ".gif"),
        ("a.bmp", ".bmp"),
        ("a.tif", ".tif"),
        ("a.TIFF", ".tiff"),
        ("a.Mp4", ".mp4"),
    ],
)
def test_known_media_extension_is_kept_in_lower_case(client_name, suffix):
    assert utils.sanitize_upload_filename(client_name, "image_0") == f"image_0{suffix}"


def test_every_video_suffix_the_routes_recognize_is_kept():
    from sglang.multimodal_gen.runtime.entrypoints.action import api as action_api
    from sglang.multimodal_gen.runtime.entrypoints.openai import video_api

    for ext in sorted(action_api._ACTION_VIDEO_EXTENSIONS | video_api._VIDEO_EXTENSIONS):
        assert utils.sanitize_upload_filename("Clip" + ext.upper(), "video_0") == "video_0" + ext


@pytest.mark.parametrize("client_name", ["a.exe", "a.png.exe", "a.tar.gz", "a.p$g", "a.", "a", ".png", "", "..", None])
def test_unknown_or_missing_extension_is_dropped(client_name):
    assert utils.sanitize_upload_filename(client_name, "image_0") == "image_0"


@pytest.mark.parametrize(
    "fmt,client_name",
    [
        ("PNG", "a.png"),
        ("JPEG", "a.jpg"),
        ("JPEG", "a.jpeg"),
        ("WEBP", "a.webp"),
        ("GIF", "a.gif"),
        ("BMP", "a.bmp"),
        ("TIFF", "a.tiff"),
        ("PNG", "a"),
        ("PNG", "a.unknown"),
    ],
)
def test_every_upload_format_is_stored_and_loads(local_media, tmp_path, fmt, client_name):
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (3, 2)).save(buf, format=fmt)
    root = str(tmp_path / "uploads")
    saved = asyncio.run(
        utils.save_image_to_path(
            _Upload(client_name, buf.getvalue()), _stored_path(root, "r", 0, client_name), uploads_root=root
        )
    )
    assert vision.load_image(saved).size == (3, 2)


def test_url_and_data_url_sources_keep_choosing_their_own_extension(local_media, tmp_path):
    # A str source has no filename: the fallback stem has no extension, so the content type decides.
    import base64

    root = str(tmp_path / "uploads")
    data_url = "data:image/png;base64," + base64.b64encode(_png_bytes()).decode()
    saved = asyncio.run(utils.save_image_to_path(data_url, _stored_path(root, "r", 0, "image_0"), uploads_root=root))
    assert saved.endswith("r_0_image_0.png")
    assert vision.load_image(saved).size == (3, 2)


def test_two_uploads_in_one_request_get_different_paths(tmp_path):
    root = str(tmp_path / "uploads")
    paths = [
        asyncio.run(
            utils.save_image_to_path(
                _Upload("same.png", _png_bytes()), _stored_path(root, "req", idx, "same.png"), uploads_root=root
            )
        )
        for idx in range(2)
    ]
    assert paths[0] != paths[1]
    assert all(os.path.isfile(p) for p in paths)


def test_stored_video_is_refused_by_the_loader(monkeypatch, tmp_path):
    monkeypatch.delenv(media_io.VIDEO_INPUTS_ENV, raising=False)
    root = str(tmp_path / "uploads")
    safe_name = utils.sanitize_upload_filename("CLIP.MP4", "url_image")
    saved = asyncio.run(
        utils.save_image_to_path(_Upload("CLIP.MP4", b"ftypmp42"), os.path.join(root, f"req_{safe_name}"), uploads_root=root)
    )
    assert saved.endswith(".mp4") and "CLIP" not in saved
    with pytest.raises(ValueError, match="Video inputs are disabled"):
        vision.load_video(saved, max_frames=1)


# --- request summary log ------------------------------------------------------


@pytest.mark.parametrize("debug", [False, True])
def test_request_summary_carries_no_image_path_or_system_prompt(monkeypatch, debug):
    from sglang.multimodal_gen.runtime.pipelines_core import schedule_batch

    lines = []
    monkeypatch.setattr(
        schedule_batch,
        "logger",
        SimpleNamespace(isEnabledFor=lambda level: debug, info=lambda msg, *a, **k: lines.append(msg % a if a else msg),
                        debug=lambda *a, **k: None, warning=lambda *a, **k: None),
    )
    secret = "system-text-" + secrets.token_hex(4)
    req = schedule_batch.Req(prompt="p", negative_prompt="", guidance_scale=1.0, num_inference_steps=4,
                             num_outputs_per_prompt=1, width=64, height=64,
                             image_path="https://media.example.com/dir/pic-name.png?sig=abc")
    req.system_prompt = secret
    req.log(SimpleNamespace(pipeline_config=SimpleNamespace(embedded_cfg_scale=1.0, flow_shift=None),
                            log_requests=False))
    text = "\n".join(str(x) for x in lines)
    assert "Sampling params" in text
    for part in (secret, "media.example.com", "pic-name", "sig=abc"):
        assert part not in text


@pytest.mark.parametrize(
    "media_type,suffix",
    [
        ("image/png", ".png"),
        ("image/jpeg", ".jpg"),
        ("image/webp", ".webp"),
        ("image/svg+xml", ".jpg"),
        ("image/client-chosen-subtype", ".jpg"),
        ("image/mp4", ".jpg"),
    ],
)
def test_data_url_subtype_chooses_only_a_known_image_extension(local_media, tmp_path, media_type, suffix):
    import base64

    root = str(tmp_path / "uploads")
    data_url = f"data:{media_type};base64," + base64.b64encode(_png_bytes()).decode()
    saved = asyncio.run(utils.save_image_to_path(data_url, os.path.join(root, "r_0_image_0"), uploads_root=root))
    assert saved.endswith(f"r_0_image_0{suffix}")
    assert "client-chosen" not in saved
    assert vision.load_image(saved).size == (3, 2)
