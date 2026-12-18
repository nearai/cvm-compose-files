#!/usr/bin/env python3
"""Build unpruned DEP8 runtime artifacts on CPU during image build."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths

HERE = Path(__file__).resolve().parent
SHARE = HERE.parent


def merge_lpt_schedule() -> None:
    ep8_dir = SHARE / "ep8-perm"
    p1 = json.loads((ep8_dir / "unpruned_lpt_part1.json").read_text())
    p2 = json.loads((ep8_dir / "unpruned_lpt_part2.json").read_text())
    merged_layers = dict(p1["layers"])
    merged_layers.update(p2["layers"])
    assert len(merged_layers) == 92, f"expected 92 layers, got {len(merged_layers)}"
    merged = {
        "target_hot_per_gpu_avg": p1["target_hot_per_gpu_avg"],
        "target_cold_per_gpu_avg": p1["target_cold_per_gpu_avg"],
        "routed_gib_per_gpu": p1["routed_gib_per_gpu"],
        "note": p1["note"],
        "layers": merged_layers,
    }
    out = ep8_dir / "unpruned_lpt_schedule.json"
    out.write_text(json.dumps(merged, separators=(",", ":")) + "\n")
    print(f"merged {out} ({len(merged_layers)} layers)")


def build_humming_native() -> None:
    from humming.build import build_native

    native_dir = build_native()
    print(f"built humming native artifacts in {native_dir}")


def build_dep8_ops() -> None:
    cu_src = HERE / "dep8_v24_ops.cu"
    so_out = HERE / "dep8_v24_ops.so"
    nvcc = "/usr/local/cuda/bin/nvcc"
    cxx = os.environ.get("CXX", "g++")
    inc_flags = [x for p in include_paths(device_type="cuda") for x in ("-isystem", p)]
    inc_flags += ["-isystem", "/usr/include/python3.12"]
    lib_dirs = library_paths(device_type="cuda")
    torch_lib = str(Path(torch.__file__).resolve().parent / "lib")

    with tempfile.TemporaryDirectory(prefix="dep8-ops-build-") as td:
        obj = Path(td) / "dep8_v24_ops.cuda.o"
        nvcc_cmd = [
            nvcc,
            "-DTORCH_EXTENSION_NAME=dep8_v24_ops",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            *inc_flags,
            "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__",
            "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-D__CUDA_NO_HALF2_OPERATORS__",
            "--expt-relaxed-constexpr",
            "--compiler-options",
            "-fPIC",
            "-O3",
            "--use_fast_math",
            "-gencode=arch=compute_100a,code=sm_100a",
            "-std=c++20",
            "-c",
            str(cu_src),
            "-o",
            str(obj),
        ]
        print("+", " ".join(nvcc_cmd), flush=True)
        subprocess.run(nvcc_cmd, check=True)

        link_cmd = [
            cxx,
            str(obj),
            "-shared",
            *(f"-L{d}" for d in lib_dirs),
            f"-L{torch_lib}",
            f"-Wl,-rpath,{torch_lib}",
            "-lc10",
            "-lc10_cuda",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-ltorch",
            "-ltorch_python",
            "-lcudart",
            "-o",
            str(so_out),
        ]
        print("+", " ".join(link_cmd), flush=True)
        subprocess.run(link_cmd, check=True)
    print(f"built {so_out} ({so_out.stat().st_size} bytes)")


def main() -> int:
    merge_lpt_schedule()
    build_humming_native()
    build_dep8_ops()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
