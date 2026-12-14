"""CPU-only unit tests for patches 45 to 48 (MegaAttn/MegaMoE wo_b guard, FastLaunch, FusedMarkov bounds)."""

import os
import pathlib
import types
from unittest import mock

PATCHES_DIR = pathlib.Path(__file__).resolve().parent.parent / "patches"


def _extract_new_file(patch_name: str, rel_path: str) -> str:
    patch_file = PATCHES_DIR / patch_name
    lines = []
    in_mod = False
    for line in patch_file.read_text(encoding="utf-8").splitlines():
        if line == f"+++ b/{rel_path}":
            in_mod = True
            continue
        if in_mod:
            if line.startswith("--- "):
                break
            if line.startswith("@@ "):
                continue
            if line.startswith("+"):
                lines.append(line[1:])
    assert lines, f"{rel_path} hunk missing in {patch_file}"
    return "\n".join(lines) + "\n"


def _load_r1_lora_guard():
    src = _extract_new_file("46-mega-attn-megamoe-wob-and-r1-lora.diff", "vllm_near_dsv41_r1_lora.py")
    # Load just the pure-Python ds41f_mega_attn_lora_compatible helper without requiring CUDA/Triton.
    ns: dict = {"os": os}
    marker = "def ds41f_mega_attn_lora_compatible("
    idx = src.index(marker)
    fn_src = src[idx:]
    exec(compile(fn_src, "vllm_near_dsv41_r1_lora.py", "exec"), ns)
    return ns["ds41f_mega_attn_lora_compatible"]


def test_mega_attn_wob_lora_guard_fail_closed():
    fn = _load_r1_lora_guard()
    # No LoRA -> always compatible.
    assert fn(types.SimpleNamespace(lora_config=None)) is True

    wob_cfg = types.SimpleNamespace(lora_config=types.SimpleNamespace(target_modules=["wo_b"]))
    qkv_cfg = types.SimpleNamespace(lora_config=types.SimpleNamespace(target_modules=["wo_b", "q_proj"]))
    none_cfg = types.SimpleNamespace(lora_config=types.SimpleNamespace(target_modules=None))
    empty_cfg = types.SimpleNamespace(lora_config=types.SimpleNamespace(target_modules=[]))

    # Opt-in off by default.
    with mock.patch.dict(os.environ, {}, clear=True):
        assert fn(wob_cfg) is False

    # Opt-in on: allows wo_b-only, rejects None / empty / attention-targeted LoRA.
    with mock.patch.dict(os.environ, {"DS41F_MEGA_ATTN_WOB_LORA": "1"}, clear=True):
        assert fn(wob_cfg) is True
        assert fn(qkv_cfg) is False
        assert fn(none_cfg) is False
        assert fn(empty_cfg) is False


def test_fused_markov_bounds_clamp_present():
    txt = (PATCHES_DIR / "48-dspark-l0-broadcast-mega-mhc-markov-safe.diff").read_text(encoding="utf-8")
    assert "tl.where(is_valid & (token >= 0) & (token < VOCAB), token, tl.full((), 0, tl.int64))" in txt


def test_switches_opt_in_by_default():
    expected_opt_in = [
        ("45-engram-v5-priv-staging-and-prestage-opt.diff", 'os.environ.get("VLLM_NEAR_ENGRAM_ASYNC_INFWD", "0")'),
        ("45-engram-v5-priv-staging-and-prestage-opt.diff", "os.environ.get('VLLM_NEAR_PRESTAGE_OPT', '0')"),
        ("46-mega-attn-megamoe-wob-and-r1-lora.diff", 'os.environ.get("DS41F_MEGA_ATTN_WOB_LORA", "0")'),
        ("46-mega-attn-megamoe-wob-and-r1-lora.diff", 'os.environ.get("DS41F_R1_LORA_FUSE", "0")'),
        ("47-b200-fastlaunch.diff", 'os.environ.get("VLLM_LAB_FAST_LAUNCH", "0")'),
        ("48-dspark-l0-broadcast-mega-mhc-markov-safe.diff", "os.environ.get('DS41F_DSPARK_L0_BROADCAST', '0')"),
        ("48-dspark-l0-broadcast-mega-mhc-markov-safe.diff", "os.environ.get('DS41F_MEGA_MHC_AUX', '0')"),
    ]
    for fn, needle in expected_opt_in:
        txt = (PATCHES_DIR / fn).read_text(encoding="utf-8")
        assert needle in txt, f"Expected opt-in default {needle!r} in {fn}"


if __name__ == "__main__":
    test_mega_attn_wob_lora_guard_fail_closed()
    test_fused_markov_bounds_clamp_present()
    test_switches_opt_in_by_default()
    print("ALL PASS")
