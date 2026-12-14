"""CPU-only unit tests for opt-in async overlapped Engram staging."""

import importlib.util
import os
import pathlib
import sys
import types
from unittest import mock


def _extract_module_from_patch() -> str:
    patch_file = pathlib.Path(__file__).resolve().parent.parent / "patches" / "44-engram-async-prefill.diff"
    lines = []
    in_mod = False
    for line in patch_file.read_text().splitlines():
        if line.startswith("+++ b/vllm_near_async_engram.py"):
            in_mod = True
            continue
        if in_mod:
            if line.startswith("--- "):
                break
            if line.startswith("@@ "):
                continue
            if line.startswith("+"):
                lines.append(line[1:])
    assert lines, f"vllm_near_async_engram.py hunk missing in {patch_file}"
    return "\n".join(lines) + "\n"


def _has_module(name: str) -> bool:
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _ensure_stubs():
    if not _has_module("torch"):
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = object
        torch_mod.device = object
        torch_mod.int32 = "int32"
        torch_mod.cuda = types.SimpleNamespace(
            is_current_stream_capturing=lambda: False,
            current_stream=lambda: types.SimpleNamespace(wait_event=lambda ev: None),
        )
        sys.modules["torch"] = torch_mod

    if not _has_module("triton"):
        triton_mod = types.ModuleType("triton")
        triton_mod.jit = lambda fn: fn
        tl_mod = types.ModuleType("triton.language")
        tl_mod.constexpr = object
        triton_mod.language = tl_mod
        sys.modules["triton"] = triton_mod
        sys.modules["triton.language"] = tl_mod

    if not _has_module("vllm.compilation.breakable_cudagraph"):
        vllm_pkg = sys.modules.setdefault("vllm", types.ModuleType("vllm"))
        comp_pkg = sys.modules.setdefault("vllm.compilation", types.ModuleType("vllm.compilation"))
        bcg_mod = types.ModuleType("vllm.compilation.breakable_cudagraph")

        class _BreakableCUDAGraphCapture:
            @classmethod
            def is_active(cls) -> bool:
                return False

        bcg_mod.BreakableCUDAGraphCapture = _BreakableCUDAGraphCapture
        vllm_pkg.compilation = comp_pkg
        comp_pkg.breakable_cudagraph = bcg_mod
        sys.modules["vllm.compilation.breakable_cudagraph"] = bcg_mod


def _load_module():
    _ensure_stubs()
    if _has_module("vllm_near_async_engram"):
        import vllm_near_async_engram as mod
    else:
        mod = types.ModuleType("vllm_near_async_engram")
        exec(compile(_extract_module_from_patch(), "vllm_near_async_engram.py", "exec"), mod.__dict__)
        sys.modules["vllm_near_async_engram"] = mod
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    return mod, BreakableCUDAGraphCapture


def _fake_hashes(nt: int):
    return types.SimpleNamespace(shape=(nt, 2, 8), ndim=3, dtype="int32")


def _fake_engrams(dim0=128, blk0=32, dim1=128, blk1=32):
    bf16 = getattr(sys.modules.get("torch"), "bfloat16", "bfloat16")
    e0 = types.SimpleNamespace(
        embed_tokens=types.SimpleNamespace(
            dim=dim0, block_size=blk0, head_start=0, part_n_hash_cols=8, n_hash_cols=8
        ),
        staged_rows=types.SimpleNamespace(shape=(4096, 8, dim0), dtype=bf16, is_contiguous=lambda: True),
    )
    e1 = types.SimpleNamespace(
        embed_tokens=types.SimpleNamespace(
            dim=dim1, block_size=blk1, head_start=0, part_n_hash_cols=8, n_hash_cols=8
        ),
        staged_rows=types.SimpleNamespace(shape=(4096, 8, dim1), dtype=bf16, is_contiguous=lambda: True),
    )
    return [e0, e1]


def test_default_infwd_off():
    mod, _ = _load_module()
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_NEAR_ENGRAM_ASYNC")}
    with mock.patch.dict(os.environ, env, clear=True), \
         mock.patch.object(mod.torch.cuda, "is_current_stream_capturing", return_value=False):
        assert mod.async_stage_infwd(_fake_hashes(4096), _fake_engrams(), "cuda:0") is False


def test_default_min_nt_above_2048():
    mod, bcg_cls = _load_module()
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_NEAR_ENGRAM_ASYNC")}
    env["VLLM_NEAR_ENGRAM_ASYNC_INFWD"] = "1"
    with mock.patch.dict(os.environ, env, clear=True), \
         mock.patch.object(mod.torch.cuda, "is_current_stream_capturing", return_value=False), \
         mock.patch.object(bcg_cls, "is_active", return_value=False):
        assert mod.async_stage_infwd(_fake_hashes(2048), _fake_engrams(), "cuda:0") is False


def test_skips_during_cuda_graph_capture():
    mod, bcg_cls = _load_module()
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_NEAR_ENGRAM_ASYNC")}
    env["VLLM_NEAR_ENGRAM_ASYNC_INFWD"] = "1"

    with mock.patch.dict(os.environ, env, clear=True):
        with mock.patch.object(mod.torch.cuda, "is_current_stream_capturing", return_value=True), \
             mock.patch.object(bcg_cls, "is_active", return_value=False):
            assert mod.async_stage_infwd(_fake_hashes(2049), _fake_engrams(), "cuda:0") is False

        with mock.patch.object(mod.torch.cuda, "is_current_stream_capturing", return_value=False), \
             mock.patch.object(bcg_cls, "is_active", return_value=True):
            assert mod.async_stage_infwd(_fake_hashes(2049), _fake_engrams(), "cuda:0") is False


def test_skips_mismatched_block_size():
    mod, bcg_cls = _load_module()
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_NEAR_ENGRAM_ASYNC")}
    env["VLLM_NEAR_ENGRAM_ASYNC_INFWD"] = "1"
    with mock.patch.dict(os.environ, env, clear=True), \
         mock.patch.object(mod.torch.cuda, "is_current_stream_capturing", return_value=False), \
         mock.patch.object(bcg_cls, "is_active", return_value=False):
        assert mod.async_stage_infwd(_fake_hashes(2049), _fake_engrams(blk0=32, blk1=64), "cuda:0") is False


if __name__ == "__main__":
    test_default_infwd_off()
    test_default_min_nt_above_2048()
    test_skips_during_cuda_graph_capture()
    test_skips_mismatched_block_size()
    print("ALL PASS")
