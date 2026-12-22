"""Unpruned Kimi-K3.1 DEP8 mixed 3-bit and 2-bit NVFP4(E4M3/16) runtime with SM100 PDL P2P ops."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import sys
from typing import Any

import torch
import torch.distributed as dist

_logger = logging.getLogger(__name__)

_SHARE_DIR = "/usr/share/nearai/vllm-v0.1.0-kimi-k31-r6"
_RT_DIR = f"{_SHARE_DIR}/unpruned-runtime"
if os.path.isdir(_RT_DIR) and _RT_DIR not in sys.path:
    sys.path.insert(0, _RT_DIR)

os.environ.setdefault("HUMMING_CACHE_DIR", "/root/.cache/vllm/humming")

from humming import dtypes, ops as hops
from humming.config import GemmType, InputQuantizationMode, LayerConfig
from humming.ops.gemm import humming_gemm
from humming.ops.utils import init_humming_launcher
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_layer_config, transform_humming_tensors
from humming.tune import get_heuristics_config

_PREQUANT_CACHE: dict[str, Any] = {}
_PREQUANT_LAYERS: dict[int, dict[str, torch.Tensor | None]] = {}

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.ep.comm import (
    stride as _ep_stride,
)
try:
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.ep.comm import (
        universal_invalid_expert_id as _ep_invalid_eid,
    )
except ImportError:
    def _ep_invalid_eid(rank: int, ranks: int, min_experts: int = 896) -> int:
        if ranks <= 1:
            return 0
        return (min_experts - 1) if rank == 0 else 0

from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk

D_LAT = 3584
I_FULL = 3072
TOPK = 16
PKT_STRIDE = 2048  # [0..1792) x_fp4, [1792..2016) sf_i32 (56 x int32), [2016..2020) float tok_sc
MAX_DECODE_ROWS = 1280
# Exact worst-case bound (every token routing all TOPK experts to one rank), so
# decode pairs can never be silently dropped under routing skew.
MAX_DECODE_PAIRS = MAX_DECODE_ROWS * TOPK

_OPS = None
_LOCKS: dict[int, torch.Tensor] = {}
_LAYER_CONFIGS: dict[tuple, tuple] = {}
_TC_CACHE: dict[tuple, str] = {}
_WS: dict[str, torch.Tensor] | None = None
_STAGING: dict[int, dict[str, torch.Tensor]] = {}
_BIAS_PERM_CACHE: dict[int, tuple[list[int], list[int]]] | None = None
_EHOT_CACHE: dict[int, int] | None = None



_CC_GROUPED_STR = json.dumps({"gemm_type": "grouped_contiguous"})


def _get_dep8_ops():
    global _OPS
    if _OPS is None:
        so = f"{_RT_DIR}/dep8_v24_ops.so"
        sp = importlib.util.spec_from_file_location("dep8_v24_ops", so)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        _OPS = m
    return _OPS



def _empty_oom_safe(shape, device, dtype):
    try:
        return torch.empty(shape, device=device, dtype=dtype)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return torch.empty(shape, device=device, dtype=dtype)


def _get_locks(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else 0
    if idx not in _LOCKS:
        _LOCKS[idx] = torch.zeros(1024, device=device, dtype=torch.int32)
    return _LOCKS[idx]


def _get_sm100_tc(tier: str, lc: LayerConfig, rows: int, is_w13: bool) -> str | None:
    """Per-tier (pure2 / mixed / pure3) SM100 UMMA tile schedule for DEP8."""
    if os.environ.get("KIMI_DEP8_NF3_SM100_TUNE", "1") != "1":
        return None
    if rows > 2048:
        bm, bn, st, ctas, ctag, dq = 256, 128, 4, 1, 2, 2
    elif tier == "pure2":
        if rows < 256:
            bm, bn, st, ctas, ctag, dq = (32, 128, 4, 2, 1, 1) if is_w13 else (16, 128, 4, 2, 1, 1)
        elif rows <= 640:
            bm, bn, st, ctas, ctag, dq = (32, 128, 4, 2, 1, 1)
        else:
            bm, bn, st, ctas, ctag, dq = (64, 128, 4, 2, 1, 1)
    elif tier == "pure3":
        if rows < 256:
            bm, bn, st, ctas, ctag, dq = (16, 256, 5, 1, 1, 2) if is_w13 else (32, 256, 5, 1, 2, 2)
        elif rows <= 640:
            bm, bn, st, ctas, ctag, dq = (32, 256, 5, 1, 2, 2) if is_w13 else (32, 128, 4, 2, 1, 1)
        else:
            bm, bn, st, ctas, ctag, dq = (64, 256, 5, 1, 2, 2) if is_w13 else (48, 128, 4, 2, 1, 1)
    else:  # mixed
        if rows < 256:
            bm, bn, st, ctas, ctag, dq = (32, 256, 5, 1, 2, 2) if is_w13 else (16, 128, 4, 2, 1, 1)
        elif rows <= 640:
            bm, bn, st, ctas, ctag, dq = (32, 256, 5, 1, 2, 2) if is_w13 else (32, 128, 4, 2, 1, 1)
        elif rows <= 1024:
            bm, bn, st, ctas, ctag, dq = (64, 256, 5, 1, 2, 2) if is_w13 else (32, 128, 4, 2, 1, 1)
        elif rows <= 1200:
            bm, bn, st, ctas, ctag, dq = (64, 256, 5, 1, 2, 2) if is_w13 else (48, 128, 4, 2, 1, 1)
        else:
            bm, bn, st, ctas, ctag, dq = (64, 256, 5, 1, 2, 2) if is_w13 else (48, 256, 4, 1, 2, 2)

    key = (id(lc), bm, bn, st, ctas, ctag, dq)
    if key in _TC_CACHE:
        return _TC_CACHE[key]
    base = dict(get_heuristics_config(lc, 2048, gemm_type=GemmType.GROUPED_CONTIGUOUS))
    base.update(
        mma_type="umma",
        block_shape=(bm, bn, 256),
        warp_shape=(bm, 32, 256),
        num_stages=st,
        num_ctas_per_sm=ctas,
        umma_num_dequant_warpgroups=dq,
        umma_cta_group_size=ctag,
        use_pdl=True,
        use_stream_k=False,
        output_chunk_rows=0,
    )
    tc_str = json.dumps(base)
    _TC_CACHE[key] = tc_str
    return tc_str


def _get_workspace(device: torch.device, max_e: int) -> dict[str, torch.Tensor]:
    global _WS
    if _WS is None:
        _WS = {
            "offs": torch.empty(max_e + 1, device=device, dtype=torch.int32),
            "blk_cnts": torch.empty((128 * 128,), device=device, dtype=torch.int32),
            "slot_idx": torch.empty((MAX_DECODE_ROWS, TOPK), device=device, dtype=torch.int32),
            "x_perm": torch.empty((MAX_DECODE_PAIRS, D_LAT // 2), device=device, dtype=torch.uint8),
            "sf_perm": torch.empty((MAX_DECODE_PAIRS, D_LAT // 64), device=device, dtype=torch.int32),
            "tok_sc": torch.empty((MAX_DECODE_PAIRS, 1), device=device, dtype=torch.float32),
            "gu_buf": torch.empty((MAX_DECODE_PAIRS, 2 * I_FULL), device=device, dtype=torch.bfloat16),
            "a_fp4": torch.empty((MAX_DECODE_PAIRS, I_FULL // 2), device=device, dtype=torch.uint8),
            "a_sf": torch.empty((MAX_DECODE_PAIRS, I_FULL // 64), device=device, dtype=torch.int32),
            "a_tok_sc": torch.empty((MAX_DECODE_PAIRS, 1), device=device, dtype=torch.float32),
            "y_perm": torch.empty((MAX_DECODE_PAIRS, D_LAT), device=device, dtype=torch.bfloat16),
            "dummy_bf16": torch.empty((1, D_LAT), device=device, dtype=torch.bfloat16),
            "dummy_q": torch.empty((1, D_LAT), device=device, dtype=torch.float8_e4m3fn),
            "dummy_s": torch.empty((D_LAT // 512, 4), device=device, dtype=torch.int32).t()[:1],
        }
    return _WS


def _get_layer_configs(mode: str, num_e: int, device: torch.device):
    key = (mode, num_e, D_LAT, I_FULL)
    if key in _LAYER_CONFIGS:
        return _LAYER_CONFIGS[key]
    in_sch = HummingInputSchema(
        a_dtype=dtypes.float4e2m1,
        input_scale_dtype=dtypes.float8e4m3,
        input_scale_group_size=16,
        input_quant_mode=InputQuantizationMode.DynamicGroupToken,
    )
    if mode in ("nvfp4_b5_3b", "nvfp4_mixed"):
        sch = HummingWeightSchema(
            b_dtype="float3e0m2", bs_dtype="float8e4m3", weight_scale_group_size=16,
            weight_scale_2_type="tensor", has_zero_point=False,
        )
    else:
        sch = HummingWeightSchema(
            b_dtype="float2e0m1", bs_dtype="float8e4m3", weight_scale_group_size=16,
            weight_scale_2_type="tensor", has_zero_point=False,
        )
    lc13 = prepare_layer_config(2 * I_FULL, D_LAT, sch, in_sch, num_experts=num_e, torch_dtype=torch.bfloat16, device=device)
    lc2 = prepare_layer_config(D_LAT, I_FULL, sch, in_sch, num_experts=num_e, torch_dtype=torch.bfloat16, device=device)
    if mode == "nvfp4_mixed":
        lc13 = LayerConfig(**{**lc13.to_dict(), "use_mixed_b3_b2": True})
        lc2 = LayerConfig(**{**lc2.to_dict(), "use_mixed_b3_b2": True})
    val = (lc13, lc2, lc13.to_str(), lc2.to_str())
    _LAYER_CONFIGS[key] = val
    return val


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_prequant_dir(model_dir: str) -> str | None:
    if "dir" in _PREQUANT_CACHE:
        return _PREQUANT_CACHE["dir"]
    cand = os.environ.get("KIMI_DEP8_PREQUANT_DIR", "").strip()
    if cand:
        if not os.path.isfile(os.path.join(cand, "manifest.json")):
            raise FileNotFoundError(f"KIMI_DEP8_PREQUANT_DIR={cand!r} is missing manifest.json")
        _PREQUANT_CACHE["dir"] = cand
        return cand
    if model_dir:
        local_pq = os.path.join(model_dir, "dep8_prequant")
        if os.path.isfile(os.path.join(local_pq, "manifest.json")):
            _PREQUANT_CACHE["dir"] = local_pq
            return local_pq
        if not os.path.isdir(model_dir):
            try:
                from huggingface_hub import snapshot_download
                rev = os.environ.get("VLLM_MODEL_REVISION", "").strip() or None
                if rev is None:
                    for i, arg in enumerate(sys.argv):
                        if arg == "--revision" and i + 1 < len(sys.argv):
                            rev = sys.argv[i + 1]
                            break
                        if arg.startswith("--revision="):
                            rev = arg.split("=", 1)[1]
                            break
                snap = snapshot_download(model_dir, revision=rev, local_files_only=True)
                snap_pq = os.path.join(snap, "dep8_prequant")
                if os.path.isfile(os.path.join(snap_pq, "manifest.json")):
                    _PREQUANT_CACHE["dir"] = snap_pq
                    return snap_pq
            except Exception as exc:
                _logger.warning(
                    "Local HuggingFace snapshot lookup failed for %r while probing dep8_prequant: %s",
                    model_dir,
                    exc,
                )
    _PREQUANT_CACHE["dir"] = None
    return None


def _load_tier_plan(num_experts: int, model_dir: str = ""):
    global _BIAS_PERM_CACHE, _EHOT_CACHE
    if _BIAS_PERM_CACHE is not None and _EHOT_CACHE is not None:
        return _BIAS_PERM_CACHE, _EHOT_CACHE
    _BIAS_PERM_CACHE = {}
    _EHOT_CACHE = {}
    pq_dir = _resolve_prequant_dir(model_dir)
    env_cfg = os.environ.get("KIMI_DEP8_NF3_LPT_PERM", "").strip()
    if env_cfg:
        if not os.path.isfile(env_cfg):
            raise FileNotFoundError(f"KIMI_DEP8_NF3_LPT_PERM={env_cfg!r} does not exist")
        cfg = env_cfg
    elif pq_dir and os.path.isfile(os.path.join(pq_dir, "schedule.json")):
        cfg = os.path.join(pq_dir, "schedule.json")
    else:
        cfg = f"{_SHARE_DIR}/ep8-perm/unpruned_lpt_schedule.json"
    if not os.path.isfile(cfg):
        raise FileNotFoundError(f"DEP8 mixed-bit schedule not found: {cfg!r}")
    if pq_dir is not None:
        manifest = json.load(open(os.path.join(pq_dir, "manifest.json")))
        expected_sha = manifest.get("schedule_sha256")
        if expected_sha:
            pq_sched = os.path.join(pq_dir, "schedule.json")
            if os.path.abspath(cfg) == os.path.abspath(pq_sched):
                actual_sha = _sha256_file(cfg)
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"Prequant schedule SHA-256 mismatch for {cfg}: "
                        f"got {actual_sha}, expected {expected_sha}"
                    )
    data = json.load(open(cfg))
    layers = data.get("layers", data)
    for k, v in layers.items():
        if not isinstance(v, dict) or "phys_to_orig" not in v:
            continue
        p2o = [int(x) for x in v["phys_to_orig"]]
        if len(p2o) != num_experts or sorted(p2o) != list(range(num_experts)):
            raise ValueError(f"Invalid phys_to_orig permutation for layer {k} in {cfg}")
        o2p = [0] * num_experts
        for p_i, oe in enumerate(p2o):
            o2p[oe] = p_i
        _BIAS_PERM_CACHE[int(k)] = (o2p, p2o)
        if "e_hot" not in v:
            raise ValueError(f"Missing e_hot for layer {k} in {cfg}")
        _EHOT_CACHE[int(k)] = int(v["e_hot"])
    if not _BIAS_PERM_CACHE:
        raise RuntimeError(f"No valid layer entries loaded from DEP8 schedule {cfg!r}")
    return _BIAS_PERM_CACHE, _EHOT_CACHE


@torch.no_grad()
def _quantize_nvfp4_tier_streaming(
    w_pk: torch.Tensor, w_sc: torch.Tensor, bits: int
) -> dict[str, torch.Tensor]:
    """Streaming CUDA MXFP4 -> FWHT_16 -> 9-neighbor fine-E4M3 MSE + 4/6 NVFP4 (bits=3 or bits=2)."""
    ops = _get_dep8_ops()
    E, N, K_half = w_pk.shape
    K = K_half * 2
    dev = w_pk.device
    max_lv = 6.0 if bits == 3 else 1.5

    g_sc = (torch.pow(2.0, (w_sc.amax(dim=(1, 2)).float() - 127.0)) * 24.0 / (max_lv * 448.0)).clamp(min=1e-12).contiguous()

    q_pk_all = torch.empty((E, N, K * bits // 32), device=dev, dtype=torch.int32)
    sc_u8_all = torch.empty((E, N, K // 16), device=dev, dtype=torch.uint8)

    step_e = 8
    q_buf = torch.empty((min(step_e, E), N, K), device=dev, dtype=torch.int32)
    for es in range(0, E, step_e):
        ee = min(E, es + step_e)
        bs = ee - es
        qb = q_buf[:bs]
        ops.quant_nvfp4_b5_r16_from_mxfp4(
            w_pk[es:ee].contiguous(), w_sc[es:ee].contiguous(), g_sc[es:ee].contiguous(),
            qb, sc_u8_all[es:ee], bits,
        )
        q_pk_all[es:ee] = hops.pack_weight(qb, bits)
    del q_buf
    return {
        "weight": q_pk_all,
        "weight_scale": sc_u8_all.view(torch.float8_e4m3fn),
        "weight_scale_2": (g_sc * 0.5).view(E).contiguous(),
    }


def clear_dep8_nf3_scratch():
    _STAGING.clear()
    _PREQUANT_LAYERS.clear()
    torch.cuda.empty_cache()


class V22SupernovaNVFP4Dep8KimiExperts(torch.nn.Module):
    """100% Unpruned DEP8 V19 APEX NVFP4(E4M3/16) Direct-P2P + PDL + Fused Unperm-Combine-RMSNorm-FP8."""

    _is_dep8_nf3_experts = True
    _is_dep8_b5_experts = True
    _is_dep8_nvfp4_experts = True
    _is_dep8_singlepass_experts = True
    hot_mode = "v22_klopt_nvfp4"

    def __init__(
        self,
        *,
        layer_idx: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        activation_situ_beta: float,
        activation_situ_linear_beta: float,
        renormalize: bool,
        num_expert_group: int,
        topk_group: int,
        scoring_func: str,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        parent_gate: torch.nn.Module,
        model_dir: str = "/models/Kimi-K3.1-Pro",
        device: torch.device | None = None,
        **_extra,
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.situ_beta = float(activation_situ_beta or 4.0)
        self.situ_linear_beta = float(activation_situ_linear_beta or 25.0)
        self.renormalize = bool(renormalize)
        self.num_expert_group = int(num_expert_group or 1)
        self.topk_group = int(topk_group or 1)
        self.scoring_func = str(scoring_func or "sigmoid")
        self.routed_scaling_factor = float(routed_scaling_factor or 1.0)
        self.e_score_correction_bias = e_score_correction_bias
        self._parent_gate = parent_gate
        self.model_dir = str(model_dir or "")
        self.device = device if device is not None else torch.device(f"cuda:{torch.cuda.current_device()}")

        ep_group = get_ep_group()
        self.ep_rank = int(ep_group.rank_in_group)
        self.ep_size = int(ep_group.world_size)
        if self.num_experts % self.ep_size != 0:
            raise ValueError(
                f"num_experts={self.num_experts} not divisible by ep_size={self.ep_size}"
            )
        self.local_num_experts = self.num_experts // self.ep_size
        if not (1 <= self.local_num_experts <= 127):
            raise ValueError(
                f"DEP8 NVFP4 kernels require 1 <= local_num_experts <= 127, "
                f"got {self.local_num_experts} (num_experts={self.num_experts}, ep_size={self.ep_size})"
            )
        if self.top_k != TOPK:
            raise ValueError(f"DEP8 NVFP4 kernels require top_k={TOPK}, got {self.top_k}")
        if self.hidden_size != D_LAT:
            raise ValueError(
                f"DEP8 NVFP4 kernels require hidden_size={D_LAT}, got {self.hidden_size}"
            )
        if self.intermediate_size != I_FULL:
            raise ValueError(
                f"DEP8 NVFP4 kernels require intermediate_size={I_FULL}, got {self.intermediate_size}"
            )
        self.local_expert_offset = self.ep_rank * self.local_num_experts

        perm_map, ehot_map = _load_tier_plan(self.num_experts, self.model_dir)
        if self.layer_idx not in perm_map or self.layer_idx not in ehot_map:
            raise KeyError(
                f"Layer {self.layer_idx} missing from DEP8 mixed-bit schedule"
            )
        self.orig_to_phys, self.phys_to_orig = perm_map[self.layer_idx]
        self.e_hot = int(ehot_map[self.layer_idx])
        if self.e_hot < 0 or self.e_hot > self.local_num_experts:
            raise ValueError(
                f"Layer {self.layer_idx}: invalid e_hot={self.e_hot} for "
                f"local_num_experts={self.local_num_experts}"
            )
        self.e_cold = self.local_num_experts - self.e_hot
        self._gate_permuted = False

        if self.e_hot == 0:
            self.layer_tier = "pure2"
            self.lc13_hot_tr = self.lc2_hot_tr = self.lc13_cold_tr = self.lc2_cold_tr = None
            self.lc13, self.lc2, self.lc13_str, self.lc2_str = _get_layer_configs("nvfp4_nf2_2b", self.local_num_experts, self.device)
        elif self.e_cold == 0:
            self.layer_tier = "pure3"
            self.lc13_hot_tr = self.lc2_hot_tr = self.lc13_cold_tr = self.lc2_cold_tr = None
            self.lc13, self.lc2, self.lc13_str, self.lc2_str = _get_layer_configs("nvfp4_b5_3b", self.local_num_experts, self.device)
        else:
            self.layer_tier = "mixed"
            self.lc13_hot_tr, self.lc2_hot_tr, _, _ = _get_layer_configs("nvfp4_b5_3b", self.e_hot, self.device)
            self.lc13_cold_tr, self.lc2_cold_tr, _, _ = _get_layer_configs("nvfp4_nf2_2b", self.e_cold, self.device)
            self.lc13, self.lc2, self.lc13_str, self.lc2_str = _get_layer_configs("nvfp4_mixed", self.local_num_experts, self.device)

        self._finalized = False
        self._received = 0
        self._expected = self.local_num_experts * 6

        self.w13_hot_q = self.w13_cold_q = self.w13_sc = self.w13_sc2 = None
        self.w2_hot_q = self.w2_cold_q = self.w2_sc = self.w2_sc2 = None

    def ingest_mxfp4_tensor(self, orig_eid: int, proj: str, kind: str, tensor: torch.Tensor) -> None:
        phys_eid = self.orig_to_phys[orig_eid]
        if (phys_eid // self.local_num_experts) != self.ep_rank:
            return
        assert not self._finalized, f"Layer {self.layer_idx}: local ingest called AFTER finalize!"
        slot = phys_eid - self.local_expert_offset
        st = _STAGING.get(self.layer_idx)
        if st is None:
            E = self.local_num_experts
            st = {
                "w13_pk": torch.empty((E, 2 * I_FULL, D_LAT // 2), device=self.device, dtype=torch.uint8),
                "w13_sc": torch.empty((E, 2 * I_FULL, D_LAT // 32), device=self.device, dtype=torch.uint8),
                "w2_pk": torch.empty((E, D_LAT, I_FULL // 2), device=self.device, dtype=torch.uint8),
                "w2_sc": torch.empty((E, D_LAT, I_FULL // 32), device=self.device, dtype=torch.uint8),
            }
            _STAGING[self.layer_idx] = st

        t = tensor.to(self.device, non_blocking=True)
        if proj == "w1":
            if kind == "weight_packed": st["w13_pk"][slot, :I_FULL].copy_(t)
            else: st["w13_sc"][slot, :I_FULL].copy_(t)
        elif proj == "w3":
            if kind == "weight_packed": st["w13_pk"][slot, I_FULL:].copy_(t)
            else: st["w13_sc"][slot, I_FULL:].copy_(t)
        elif proj == "w2":
            if kind == "weight_packed": st["w2_pk"][slot].copy_(t)
            else: st["w2_sc"][slot].copy_(t)
        else:
            return

        self._received += 1
        if self._received == self._expected:
            self._finalize_layer_weights()

    @torch.no_grad()
    def _finalize_layer_weights(self) -> None:
        if self._finalized:
            return
        st = _STAGING.pop(self.layer_idx, None)
        if st is None:
            raise RuntimeError(f"Layer {self.layer_idx}: missing staging buffer ({self._received}/{self._expected})")
        eh = self.e_hot

        if self.e_hot == 0 or self.e_cold == 0:
            bits = 2 if self.e_hot == 0 else 3
            q13 = _quantize_nvfp4_tier_streaming(st["w13_pk"], st["w13_sc"], bits)
            t13 = transform_humming_tensors(self.lc13, q13)
            del q13, st["w13_pk"], st["w13_sc"]
            self.w13_hot_q, self.w13_sc, self.w13_sc2 = t13["weight"], t13["weight_scale"], t13["weight_scale_2"]
            self.w13_cold_q = None

            q2 = _quantize_nvfp4_tier_streaming(st["w2_pk"], st["w2_sc"], bits)
            t2 = transform_humming_tensors(self.lc2, q2)
            del q2, st["w2_pk"], st["w2_sc"], st
            self.w2_hot_q, self.w2_sc, self.w2_sc2 = t2["weight"], t2["weight_scale"], t2["weight_scale_2"]
            self.w2_cold_q = None
        else:
            q13_h = _quantize_nvfp4_tier_streaming(st["w13_pk"][:eh], st["w13_sc"][:eh], 3)
            t13_h = transform_humming_tensors(self.lc13_hot_tr, q13_h)
            del q13_h
            q13_c = _quantize_nvfp4_tier_streaming(st["w13_pk"][eh:], st["w13_sc"][eh:], 2)
            t13_c = transform_humming_tensors(self.lc13_cold_tr, q13_c)
            del q13_c, st["w13_pk"], st["w13_sc"]
            self.w13_hot_q = t13_h["weight"]
            self.w13_cold_q = t13_c["weight"]
            self.w13_sc = torch.cat([t13_h["weight_scale"], t13_c["weight_scale"]], dim=0).contiguous()
            self.w13_sc2 = torch.cat([t13_h["weight_scale_2"], t13_c["weight_scale_2"]], dim=0).contiguous()
            del t13_h, t13_c

            q2_h = _quantize_nvfp4_tier_streaming(st["w2_pk"][:eh], st["w2_sc"][:eh], 3)
            t2_h = transform_humming_tensors(self.lc2_hot_tr, q2_h)
            del q2_h
            q2_c = _quantize_nvfp4_tier_streaming(st["w2_pk"][eh:], st["w2_sc"][eh:], 2)
            t2_c = transform_humming_tensors(self.lc2_cold_tr, q2_c)
            del q2_c, st["w2_pk"], st["w2_sc"], st
            self.w2_hot_q = t2_h["weight"]
            self.w2_cold_q = t2_c["weight"]
            self.w2_sc = torch.cat([t2_h["weight_scale"], t2_c["weight_scale"]], dim=0).contiguous()
            self.w2_sc2 = torch.cat([t2_h["weight_scale_2"], t2_c["weight_scale_2"]], dim=0).contiguous()
            del t2_h, t2_c

        self._finalized = True
        if self.ep_rank == 0 and (self.layer_idx % 16 == 0 or self.layer_idx in (1, 92)):
            _al = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
            _rs = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
            print(
                f"[DEP8-V22-SUPERNOVA] Quantized L{self.layer_idx:02d} (NVFP4 4/6 {self.e_hot}x3b+{self.e_cold}x2b + PDL) "
                f"rank0 alloc={_al:.2f} GiB res={_rs:.2f} GiB",
                flush=True,
            )

    @torch.no_grad()
    def _try_load_prequant_layer(self) -> bool:
        pq_dir = _resolve_prequant_dir(self.model_dir)
        if not pq_dir:
            return False
        if "manifest" not in _PREQUANT_CACHE:
            manifest = json.load(open(os.path.join(pq_dir, "manifest.json")))
            if manifest.get("format") != "dep8_prequant_nvfp4_mixed_v1":
                raise RuntimeError(f"Unsupported prequant format: {manifest.get('format')}")
            if int(manifest.get("ep_size", -1)) != self.ep_size:
                raise RuntimeError(f"Prequant ep_size={manifest.get('ep_size')} != runtime ep_size={self.ep_size}")
            if "num_experts" in manifest and int(manifest["num_experts"]) != self.num_experts:
                raise RuntimeError(
                    f"Prequant num_experts={manifest['num_experts']} != runtime {self.num_experts}"
                )
            if "local_num_experts" in manifest and int(manifest["local_num_experts"]) != self.local_num_experts:
                raise RuntimeError(
                    f"Prequant local_num_experts={manifest['local_num_experts']} != runtime {self.local_num_experts}"
                )
            layer_to_group = {}
            for g_idx, lids in enumerate(manifest["groups"]):
                for li in lids:
                    layer_to_group[int(li)] = g_idx
            _PREQUANT_CACHE["manifest"] = manifest
            _PREQUANT_CACHE["layer_to_group"] = layer_to_group

        if self.layer_idx not in _PREQUANT_LAYERS:
            g_idx = _PREQUANT_CACHE["layer_to_group"].get(self.layer_idx)
            if g_idx is None:
                return False
            shard_name = f"ep{self.ep_rank}_g{g_idx:02d}.safetensors"
            shard_path = os.path.join(pq_dir, shard_name)
            shards_meta = _PREQUANT_CACHE["manifest"].get("shards", {})
            shard_info = shards_meta.get(f"dep8_prequant/{shard_name}") or shards_meta.get(shard_name)
            if shard_info is not None:
                expected_bytes = shard_info.get("bytes")
                if expected_bytes is not None and os.path.getsize(shard_path) != int(expected_bytes):
                    raise RuntimeError(
                        f"Prequant shard size mismatch for {shard_path}: "
                        f"got {os.path.getsize(shard_path)}, expected {expected_bytes}"
                    )
                if os.environ.get("KIMI_DEP8_VERIFY_SHARD_SHA256", "0") == "1" and shard_info.get("sha256"):
                    actual_sha = _sha256_file(shard_path)
                    if actual_sha != shard_info["sha256"]:
                        raise RuntimeError(
                            f"Prequant shard SHA-256 mismatch for {shard_path}: "
                            f"got {actual_sha}, expected {shard_info['sha256']}"
                        )
            from safetensors import safe_open
            with safe_open(shard_path, framework="pt", device=str(self.device)) as f:
                meta = f.metadata() or {}
                fp8_keys = set(k for k in meta.get("fp8_keys", "").split(",") if k)
                for k in f.keys():
                    # Keys formatted as L{li:02d}.{attr}
                    li_s, attr = k.split(".", 1)
                    li = int(li_s[1:])
                    t = f.get_tensor(k)
                    if k in fp8_keys and t.dtype == torch.uint8:
                        t = t.view(torch.float8_e4m3fn)
                    _PREQUANT_LAYERS.setdefault(li, {})[attr] = t.contiguous()

        lt = _PREQUANT_LAYERS.pop(self.layer_idx, None)
        if lt is None:
            return False
        self.w13_hot_q = lt["w13_hot_q"]
        self.w13_cold_q = lt.get("w13_cold_q")
        self.w13_sc = lt["w13_sc"]
        self.w13_sc2 = lt["w13_sc2"]
        self.w2_hot_q = lt["w2_hot_q"]
        self.w2_cold_q = lt.get("w2_cold_q")
        self.w2_sc = lt["w2_sc"]
        self.w2_sc2 = lt["w2_sc2"]
        self._finalized = True
        if self.layer_idx % 16 == 0:
            torch.cuda.empty_cache()
        if self.ep_rank == 0 and (self.layer_idx % 16 == 0 or self.layer_idx in (1, 92)):
            _al = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
            _rs = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
            print(
                f"[DEP8-PREQUANT] Loaded L{self.layer_idx:02d} (NVFP4 4/6 {self.e_hot}x3b+{self.e_cold}x2b + PDL) "
                f"rank0 alloc={_al:.2f} GiB res={_rs:.2f} GiB",
                flush=True,
            )
        return True

    @torch.no_grad()
    def finalize_load(self) -> None:
        if not self._finalized:
            if self._received == 0 and self._try_load_prequant_layer():
                pass
            else:
                if self._received != self._expected:
                    raise RuntimeError(f"Layer {self.layer_idx} rank {self.ep_rank}: only received {self._received}/{self._expected} tensors!")
                self._finalize_layer_weights()
        if not self._gate_permuted:
            perm_t = torch.tensor(self.phys_to_orig, device=self._parent_gate.weight.device, dtype=torch.long)
            self._parent_gate.weight.data.copy_(self._parent_gate.weight.data.index_select(0, perm_t))
            if self.e_score_correction_bias is not None:
                b_dev = self.e_score_correction_bias.device
                self.e_score_correction_bias.data.copy_(self.e_score_correction_bias.data.index_select(0, perm_t.to(b_dev)))
            self._gate_permuted = True

    def _run_gemm(
        self, is_w13: bool, x_in: torch.Tensor, x_sf: torch.Tensor, x_sc2: torch.Tensor,
        offs: torch.Tensor, out: torch.Tensor, rows_hint: int, valid_m: int,
    ) -> None:
        locks = _get_locks(x_in.device)
        lc = self.lc13 if is_w13 else self.lc2
        lc_str = self.lc13_str if is_w13 else self.lc2_str
        tc_str = _get_sm100_tc(self.layer_tier, lc, rows_hint, is_w13)
        w_h = self.w13_hot_q if is_w13 else self.w2_hot_q
        w_c = self.w13_cold_q if is_w13 else self.w2_cold_q
        ws = self.w13_sc if is_w13 else self.w2_sc
        ws2 = self.w13_sc2 if is_w13 else self.w2_sc2
        if self.e_hot == 0 or self.e_cold == 0:
            humming_gemm(
                layer_config=lc_str, compute_config=_CC_GROUPED_STR, tuning_config=tc_str,
                inputs=x_in, weight=w_h, weight_scale=ws, weight_scale_2=ws2,
                input_scale=x_sf, input_scale_2=x_sc2,
                outputs=out, expert_layout=offs, locks=locks, valid_shape_m=valid_m,
            )
        else:
            humming_gemm(
                layer_config=lc_str, compute_config=_CC_GROUPED_STR, tuning_config=tc_str,
                inputs=x_in, weight=w_h, weight_cold=w_c, hot_experts=self.e_hot,
                weight_scale=ws, weight_scale_2=ws2,
                input_scale=x_sf, input_scale_2=x_sc2,
                outputs=out, expert_layout=offs, locks=locks, valid_shape_m=valid_m,
            )

    def _run_ep_decode_core(
        self,
        ep_routed: Any,
        latent: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        normed_bf16: torch.Tensor | None,
        q_fp8: torch.Tensor | None,
        s_ue8m0: torch.Tensor | None,
        m_pad: int,
        emit_fp8: bool,
    ) -> None:
        ops = _get_dep8_ops()
        dev = latent.device
        tokens = int(latent.size(0))
        row_stride = int(_ep_stride(tokens))
        if hasattr(ep_routed.buffers, "peers_for_local"):
            peers = ep_routed.buffers.peers_for_local(self.local_num_experts)
        else:
            _pc = getattr(ep_routed.buffers, "_dep8_peers_local_cache", None)
            if _pc is None:
                _pc = {}
                ep_routed.buffers._dep8_peers_local_cache = _pc
            peers = _pc.get(self.local_num_experts)
            if peers is None:
                _base = ep_routed.buffers.peers[: ep_routed.ranks + 1]
                _loc = torch.tensor([self.local_num_experts], dtype=torch.int64, device=_base.device)
                peers = torch.cat([_base, _loc], dim=0)
                _pc[self.local_num_experts] = peers
        lay = ep_routed.buffers.layout
        rows = ep_routed.ranks * row_stride
        if rows > MAX_DECODE_ROWS:
            raise ValueError(
                f"EP decode rows {rows} exceeds MAX_DECODE_ROWS={MAX_DECODE_ROWS}"
            )
        E = self.local_num_experts
        ws = _get_workspace(dev, E)

        _dp_t = getattr(self, "_cc_dep8_timer", None)
        _dp_b = getattr(self, "_cc_dep8_buf", None)
        if _dp_t is not None and _dp_b is not None: _dp_t.stamp(_dp_b, 11)

        # 1. Direct NVFP4(E4M3/16) P2P Dispatch (2048 B/row int4 burst, 1 fence_sys, PDL!)
        ops.ep_nvfp4_p2p_dispatch(
            latent.contiguous(), topk_ids.contiguous(), topk_weights.contiguous(), peers,
            ep_routed.rank, ep_routed.ranks, row_stride,
            lay.x, lay.ids, lay.weights, lay.src, lay.tdone, lay.dflag,
        )
        if _dp_t is not None and _dp_b is not None: _dp_t.stamp(_dp_b, 12)

        # 2. Local PDL-chained Permute -> w13 -> TurboNVSiTU -> w2 (NO unperm write to self.out!)
        b = ep_routed.buffers
        pkt_rx = b.x(rows).view(torch.uint8).reshape(-1)[: rows * PKT_STRIDE].view(rows, PKT_STRIDE)
        rx_ids = b.ids(rows)
        offs, blk_cnts = ws["offs"], ws["blk_cnts"]
        slot = ws["slot_idx"][:rows]
        xp, sfp, tsc = ws["x_perm"], ws["sf_perm"], ws["tok_sc"]
        gu, ap, asf, atsc, yp = ws["gu_buf"], ws["a_fp4"], ws["a_sf"], ws["a_tok_sc"], ws["y_perm"]
        vm = min(MAX_DECODE_PAIRS, max(64, rows * 2))
        grid_lim = min(MAX_DECODE_PAIRS, max(256, rows * 3))

        ops.ep_nvfp4_p2p_permute(
            pkt_rx, rx_ids, offs, slot, xp, sfp, tsc.view(-1), blk_cnts,
            self.local_expert_offset, E, D_LAT, 1,
        )
        self._run_gemm(True, xp, sfp, tsc, offs, gu, rows, vm)
        ops.fused_situ_mul_nvfp4_r16_turbo(gu, offs, ap, asf, atsc.view(-1), grid_lim, 1)
        self._run_gemm(False, ap, asf, atsc, offs, yp, rows, vm)

        if _dp_t is not None and _dp_b is not None: _dp_t.stamp(_dp_b, 13)

        # 3. FUSED Unpermute + P2P Combine + Barrier + Reduce + RMSNorm + Direct FP8(1x128) Quant (PDL!)
        inv_eid = int(_ep_invalid_eid(ep_routed.rank, ep_routed.ranks, getattr(ep_routed, "min_experts", 600)))
        eps = float(getattr(ep_routed, "eps", 1e-5))
        ops.ep_fused_unpermute_combine_rmsnorm(
            yp, slot, topk_ids.contiguous(), norm_weight,
            normed_bf16 if normed_bf16 is not None else ws["dummy_bf16"],
            q_fp8 if q_fp8 is not None else ws["dummy_q"],
            s_ue8m0 if s_ue8m0 is not None else ws["dummy_s"],
            peers, tokens, m_pad, ep_routed.rank, ep_routed.ranks, row_stride, inv_eid,
            lay.ids, lay.weights, lay.src, lay.comb, lay.cdone, lay.seen, lay.cflag,
            eps, 1 if emit_fp8 else 0,
        )
        if _dp_t is not None and _dp_b is not None: _dp_t.stamp(_dp_b, 14)

    def forward_ep_routed(
        self, ep_routed: Any, latent: torch.Tensor, topk_ids: torch.Tensor,
        topk_weights: torch.Tensor, norm_weight: torch.Tensor, normed_buf: torch.Tensor,
    ) -> torch.Tensor:
        self._run_ep_decode_core(
            ep_routed, latent, topk_ids, topk_weights, norm_weight,
            normed_buf, None, None, int(latent.size(0)), False,
        )
        return normed_buf

    def forward_ep_routed_fp8(
        self, ep_routed: Any, latent: torch.Tensor, topk_ids: torch.Tensor,
        topk_weights: torch.Tensor, norm_weight: torch.Tensor, ru_qm: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        tokens = int(latent.size(0))
        m_pad = ru_qm._compute_m_pad(tokens) if hasattr(ru_qm, "_compute_m_pad") else tokens
        aligned_m = ((m_pad + 3) // 4) * 4
        q_fp8 = torch.empty((m_pad, D_LAT), dtype=torch.float8_e4m3fn, device=latent.device)
        s_ue8 = torch.empty((D_LAT // 512, aligned_m), dtype=torch.int32, device=latent.device).t()[:m_pad]
        self._run_ep_decode_core(
            ep_routed, latent, topk_ids, topk_weights, norm_weight,
            None, q_fp8, s_ue8, m_pad, True,
        )
        return q_fp8, s_ue8, tokens, m_pad

    def _exact_local_pairs(
        self, ops: Any, ids: torch.Tensor, offs: torch.Tensor, blk_cnts: torch.Tensor
    ) -> int:
        """Exact unclamped local expert-pair count so skewed routing never drops pairs."""
        rows = int(ids.size(0))
        if rows == 0:
            return 0
        if torch.cuda.is_current_stream_capturing():
            return rows * TOPK
        ops.ep_count_local_pairs(
            ids, offs, blk_cnts, self.local_expert_offset, self.local_num_experts
        )
        return int(offs[self.local_num_experts].item())

    def _run_local_packed_nvfp4(
        self, packed: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, out_bf16: torch.Tensor
    ) -> None:
        ops = _get_dep8_ops()
        dev = packed.device
        rows = int(ids.size(0))
        E = self.local_num_experts
        ws = _get_workspace(dev, E)

        offs = torch.empty((E + 1,), device=dev, dtype=torch.int32)
        blk_cnts = ws["blk_cnts"]
        max_p = self._exact_local_pairs(ops, ids, offs, blk_cnts)
        if max_p == 0:
            out_bf16.zero_()
            return
        slot = torch.empty((rows, TOPK), device=dev, dtype=torch.int32)
        xp = torch.empty((max_p, D_LAT // 2), device=dev, dtype=torch.uint8)
        sfp = torch.empty((max_p, D_LAT // 64), device=dev, dtype=torch.int32)
        tsc = torch.empty((max_p, 1), device=dev, dtype=torch.float32)
        ops.ep_nvfp4_p2p_permute(
            packed, ids, offs, slot, xp, sfp, tsc.view(-1), blk_cnts,
            self.local_expert_offset, E, D_LAT, 0,
        )
        gu = torch.empty((max_p, 2 * I_FULL), device=dev, dtype=torch.bfloat16)
        self._run_gemm(True, xp, sfp, tsc, offs, gu, rows, max_p)
        del xp, sfp, tsc
        ap = torch.empty((max_p, I_FULL // 2), device=dev, dtype=torch.uint8)
        asf = torch.empty((max_p, I_FULL // 64), device=dev, dtype=torch.int32)
        atsc = torch.empty((max_p, 1), device=dev, dtype=torch.float32)
        ops.fused_situ_mul_nvfp4_r16_turbo(gu, offs, ap, asf, atsc.view(-1), max_p, 0)
        del gu
        yp = torch.empty((max_p, D_LAT), device=dev, dtype=torch.bfloat16)
        self._run_gemm(False, ap, asf, atsc, offs, yp, rows, max_p)
        del ap, asf, atsc
        ops.ep_weighted_unpermute_bf16(yp, slot, weights, out_bf16, 0)
        del yp, slot, offs

    def forward(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor, topk_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T = int(hidden_states.size(0))
        if topk_ids is None:
            topk_weights, topk_ids = fused_grouped_topk(
                hidden_states=hidden_states, gating_output=router_logits, topk=self.top_k,
                renormalize=self.renormalize, e_score_correction_bias=self.e_score_correction_bias.data,
                num_expert_group=self.num_expert_group, topk_group=self.topk_group,
                scoring_func=self.scoring_func, routed_scaling_factor=self.routed_scaling_factor,
            )
        else:
            topk_weights = router_logits

        ti = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
        tw = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
        ops = _get_dep8_ops()
        pchunk = int(os.environ.get("KIMI_DEP8_NF3_PREFILL_CHUNK", "24576"))

        if self.ep_size == 1:
            packed = torch.empty((T, PKT_STRIDE), device=self.device, dtype=torch.uint8)
            ops.ep_bf16_to_nvfp4_pack(hidden_states.contiguous(), packed)
            out = torch.empty_like(hidden_states)
            for s in range(0, T, pchunk):
                e = min(T, s + pchunk)
                self._run_local_packed_nvfp4(packed[s:e], ti[s:e].contiguous(), tw[s:e].contiguous(), out[s:e])
            return out

        ep_group = get_ep_group()
        t_list = None
        if is_forward_context_available():
            dp_meta = getattr(get_forward_context(), "dp_metadata", None)
            if dp_meta is not None:
                nt = getattr(dp_meta, "num_tokens_across_dp_cpu", None)
                if nt is not None and nt.numel() == self.ep_size:
                    tl = [int(x) for x in nt.tolist()]
                    if tl[self.ep_rank] == T:
                        t_list = tl
        if t_list is None:
            t_dev = torch.tensor([T], device=self.device, dtype=torch.int32)
            t_all = torch.empty(self.ep_size, device=self.device, dtype=torch.int32)
            dist.all_gather_into_tensor(t_all, t_dev, group=ep_group.device_group)
            t_list = [int(x) for x in t_all.tolist()]

        t_max = max(t_list)
        if t_max == 0:
            return torch.empty_like(hidden_states)

        # DEP8 1-SHOT FUSED 2176 B/tok NVFP4+ids+weights Prefill All-Gather (1 NCCL call instead of 3!)
        FUSED_STRIDE = 2176
        packed_local = torch.empty((t_max, FUSED_STRIDE), device=self.device, dtype=torch.uint8)
        ops.ep_bf16_to_nvfp4_pack_fused(hidden_states.contiguous(), ti.contiguous(), tw.contiguous(), packed_local)
        packed_all = torch.empty((self.ep_size * t_max, FUSED_STRIDE), device=self.device, dtype=torch.uint8)
        dist.all_gather_into_tensor(packed_all, packed_local, group=ep_group.device_group)
        del packed_local
        ti_all = packed_all[:, 2048:2112].view(torch.int32)
        tw_all = packed_all[:, 2112:2176].view(torch.float32)

        total_rows = self.ep_size * t_max
        if pchunk >= total_rows:
            # DEP8 zero-waste single-pass prefill: free packed_all (-89 MiB) after permute
            # and defer out_all (-294 MiB) until after GEMM2 -> -383 MiB peak VRAM, bit-exact!
            dev = self.device
            E = self.local_num_experts
            ws = _get_workspace(dev, E)
            offs = torch.empty((E + 1,), device=dev, dtype=torch.int32)
            blk_cnts = ws["blk_cnts"]
            max_p = self._exact_local_pairs(ops, ti_all, offs, blk_cnts)
            if max_p == 0:
                del packed_all, ti_all, tw_all, offs
                out_all = torch.zeros((total_rows, D_LAT), device=dev, dtype=torch.bfloat16)
            else:
                slot = _empty_oom_safe((total_rows, TOPK), dev, torch.int32)
                xp = _empty_oom_safe((max_p, D_LAT // 2), dev, torch.uint8)
                sfp = _empty_oom_safe((max_p, D_LAT // 64), dev, torch.int32)
                tsc = _empty_oom_safe((max_p, 1), dev, torch.float32)
                ops.ep_nvfp4_p2p_permute(
                    packed_all, ti_all, offs, slot, xp, sfp, tsc.view(-1), blk_cnts,
                    self.local_expert_offset, E, D_LAT, 0,
                )
                tw_copy = tw_all.contiguous()
                del packed_all, ti_all, tw_all
                gu = _empty_oom_safe((max_p, 2 * I_FULL), dev, torch.bfloat16)
                self._run_gemm(True, xp, sfp, tsc, offs, gu, total_rows, max_p)
                del xp, sfp, tsc
                ap = _empty_oom_safe((max_p, I_FULL // 2), dev, torch.uint8)
                asf = _empty_oom_safe((max_p, I_FULL // 64), dev, torch.int32)
                atsc = _empty_oom_safe((max_p, 1), dev, torch.float32)
                ops.fused_situ_mul_nvfp4_r16_turbo(gu, offs, ap, asf, atsc.view(-1), max_p, 0)
                del gu
                yp = _empty_oom_safe((max_p, D_LAT), dev, torch.bfloat16)
                self._run_gemm(False, ap, asf, atsc, offs, yp, total_rows, max_p)
                del ap, asf, atsc
                out_all = _empty_oom_safe((total_rows, D_LAT), dev, torch.bfloat16)
                ops.ep_weighted_unpermute_bf16(yp, slot, tw_copy, out_all, 0)
                del yp, slot, offs, tw_copy
        else:
            out_all = _empty_oom_safe((total_rows, D_LAT), self.device, torch.bfloat16)
            for s in range(0, total_rows, pchunk):
                e = min(total_rows, s + pchunk)
                self._run_local_packed_nvfp4(packed_all[s:e], ti_all[s:e], tw_all[s:e], out_all[s:e])
            del packed_all, ti_all, tw_all

        out_local = _empty_oom_safe((t_max, D_LAT), self.device, torch.bfloat16)
        dist.reduce_scatter_tensor(out_local, out_all, op=dist.ReduceOp.SUM, group=ep_group.device_group)
        del out_all
        if T >= 4096 and not getattr(self, "_warm_flushed", False):
            self._warm_flushed = True
            torch.cuda.empty_cache()
        return out_local[:T] if T < t_max else out_local
