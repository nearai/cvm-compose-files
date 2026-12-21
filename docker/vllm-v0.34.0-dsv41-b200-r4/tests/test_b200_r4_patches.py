"""CPU-only unit tests for patches 49 to 52 (split HBM Engram, zero-sync LoRA, hybrid suffix DSpark, NF4 HBM Engram)."""

import ast
import pathlib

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


def test_nf4_codebook_and_midpoints():
    src = _extract_new_file("52-engram-nf4-hbm.diff", "vllm_near_nf4_engram.py")
    tree = ast.parse(src)
    assigns = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in {"NF4_LEVELS", "NF4_MIDPOINTS"}
    ]
    ns: dict = {}
    exec(compile(ast.Module(body=assigns, type_ignores=[]), "vllm_near_nf4_engram.py", "exec"), ns)
    levels = ns["NF4_LEVELS"]
    midpoints = ns["NF4_MIDPOINTS"]
    assert len(levels) == 16
    assert len(midpoints) == 15
    assert levels[0] == -1.0 and levels[-1] == 1.0
    assert all(levels[i] < midpoints[i] < levels[i + 1] for i in range(15))


def test_nf4_triton_uses_int64_row_offsets():
    src = _extract_new_file("52-engram-nf4-hbm.diff", "vllm_near_nf4_engram.py")
    assert "token = (rows // LOCAL_HEADS).to(tl.int64)" in src
    assert "local = tl.where(owned, index - vocab_start, tl.zeros((), dtype=tl.int64)).to(tl.int64)" in src
    assert "row_w = weight_packed + local * HALF_DIM" in src
    assert "row_s = scales_bf16 + local * (DIM // QUANT_BLOCK)" in src
    assert "dst_base = rows.to(tl.int64)[:, None] * DIM" in src


def test_r4_switches_opt_in_by_default():
    expected_opt_in = [
        ("49-engram-split-hbm.diff", "os.environ.get('DS41F_ENGRAM_HBM_HASH_IDX', '')"),
        ("50-adaptive-verify-lora-zerosync.diff", 'environ.get("DS41F_ADAPTIVE_VERIFY_LORA", "0")'),
        ("50-adaptive-verify-lora-zerosync.diff", "environ.get('DS41F_ZEROSYNC_PUNICA', '0')"),
        ("51-hybrid-suffix-dspark.diff", "environ.get('DS41F_HYBRID_SUFFIX_DSPARK', '0')"),
        ("51-hybrid-suffix-dspark.diff", "environ.get('DS41F_CG_SLACK_FILL', '0')"),
        ("51-hybrid-suffix-dspark.diff", "environ.get('DS41F_FUSED_MARKOV_ADAPTIVE', '0')"),
        ("52-engram-nf4-hbm.diff", "os.environ.get('DS41F_ENGRAM_HBM_NF4_IDX', '')"),
    ]
    for fn, needle in expected_opt_in:
        txt = (PATCHES_DIR / fn).read_text(encoding="utf-8")
        assert needle in txt, f"Expected opt-in default {needle!r} in {fn}"


def test_new_modules_parse_cleanly():
    for patch_name, mod_name in [
        ("51-hybrid-suffix-dspark.diff", "vllm_near_hybrid_suffix_dspark.py"),
        ("52-engram-nf4-hbm.diff", "vllm_near_nf4_engram.py"),
    ]:
        src = _extract_new_file(patch_name, mod_name)
        ast.parse(src, filename=mod_name)


if __name__ == "__main__":
    test_nf4_codebook_and_midpoints()
    test_nf4_triton_uses_int64_row_offsets()
    test_r4_switches_opt_in_by_default()
    test_new_modules_parse_cleanly()
    print("ALL PASS")
