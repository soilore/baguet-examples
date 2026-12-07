"""BAGUET 1.0 Example [04] — Base-Bound LoRA Differential Checkpoints (.bgtd).

Demonstrates lossless differential storage for Transformer fine-tuning runs
using `baguet_sdk.ai.compress_safetensors_delta` and `decompress_safetensors_delta`,
comparing raw FP16 checkpoints vs. standalone `.bgtt` vs. base-bound `.bgtd`
deltas with SHA-256 bit-exact verification and fail-closed base tampering detection.

Usage:
    pip install baguet numpy
    python lora_delta_demo.py --dim 1024 --sparsity 0.02
"""

from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np
import baguet_sdk
from baguet_sdk import ai


def sha256_hex(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def build_base_and_lora_deltas(
    dim: int = 1024,
    sparsity: float = 0.02,
    num_runs: int = 3,
) -> dict:
    rng = np.random.default_rng(20261207)
    layer_names = [
        "attn.q_proj.weight",
        "attn.k_proj.weight",
        "attn.v_proj.weight",
        "attn.o_proj.weight",
    ]

    # Pretrained FP16 base matrices (8.00 MB raw for dim=1024)
    base_layers: dict[str, np.ndarray] = {}
    for idx, name in enumerate(layer_names):
        w = rng.normal(0.0, 0.02, size=(dim, dim)).astype(np.float16)
        # Deterministic realistic row-wise scale structure
        scale = np.linspace(0.75, 1.25, dim, dtype=np.float32)[:, None]
        base_layers[name] = np.ascontiguousarray((w.astype(np.float32) * scale).astype(np.float16))

    raw_bytes_per_ckpt = sum(int(arr.nbytes) for arr in base_layers.values())
    engine = baguet_sdk.BaguetEngine()

    t_b0 = time.perf_counter_ns()
    standalone_pkt, _ = ai.compress_safetensors_indexed(base_layers, engine=engine)
    standalone_pack_ms = (time.perf_counter_ns() - t_b0) / 1e6

    delta_sizes: list[int] = []
    pack_times_ms: list[float] = []
    restore_times_ms: list[float] = []
    first_delta_pkt = b""

    for run_idx in range(num_runs):
        ft_layers: dict[str, np.ndarray] = {}
        for name, base_arr in base_layers.items():
            adapted = base_arr.copy()
            mask = rng.random(adapted.shape) < sparsity
            delta = rng.normal(0.0, 0.0005, size=adapted.shape).astype(np.float16)
            adapted[mask] = (adapted[mask].astype(np.float32) + delta[mask].astype(np.float32)).astype(np.float16)
            ft_layers[name] = np.ascontiguousarray(adapted)

        t_p0 = time.perf_counter_ns()
        delta_pkt, _ = ai.compress_safetensors_delta(ft_layers, base_layers, engine=engine)
        pack_ms = (time.perf_counter_ns() - t_p0) / 1e6

        t_r0 = time.perf_counter_ns()
        restored = ai.decompress_safetensors_delta(delta_pkt, base_layers, engine=engine)
        restore_ms = (time.perf_counter_ns() - t_r0) / 1e6

        for name, target in ft_layers.items():
            assert sha256_hex(restored[name]) == sha256_hex(target), f"SHA-256 mismatch on run={run_idx} {name}"
            assert float(np.max(np.abs(restored[name].astype(np.float32) - target.astype(np.float32)))) == 0.0

        delta_sizes.append(len(delta_pkt))
        pack_times_ms.append(pack_ms)
        restore_times_ms.append(restore_ms)
        if run_idx == 0:
            first_delta_pkt = delta_pkt

    # Fail-closed verification: mutating 1 bit in the base checkpoint must reject restore
    tampered_base = {k: v.copy() for k, v in base_layers.items()}
    tampered_base["attn.q_proj.weight"].view(np.uint16)[0, 0] ^= 1
    tamper_rejected = False
    try:
        ai.decompress_safetensors_delta(first_delta_pkt, tampered_base, engine=engine)
    except Exception:
        tamper_rejected = True
    assert tamper_rejected, "Tampered base checkpoint must fail closed"

    # Offline audit verification roundtrip
    receipt = engine.generate_audit_receipt(first_delta_pkt)
    assert bool(receipt.get("roundtrip_verified")), "Audit receipt roundtrip must verify"

    avg_delta_bytes = sum(delta_sizes) / len(delta_sizes)
    reduction_pct = (1.0 - avg_delta_bytes / raw_bytes_per_ckpt) * 100.0
    ratio_x = raw_bytes_per_ckpt / max(1.0, avg_delta_bytes)
    total_raw_fleet = raw_bytes_per_ckpt * num_runs
    total_bgtd_fleet = len(standalone_pkt) + sum(delta_sizes)
    fleet_saved_pct = (1.0 - total_bgtd_fleet / total_raw_fleet) * 100.0

    return {
        "dim": dim,
        "sparsity": sparsity,
        "num_runs": num_runs,
        "raw_mb": raw_bytes_per_ckpt / (1024.0 * 1024.0),
        "standalone_mb": len(standalone_pkt) / (1024.0 * 1024.0),
        "avg_delta_mb": avg_delta_bytes / (1024.0 * 1024.0),
        "reduction_pct": reduction_pct,
        "ratio_x": ratio_x,
        "total_raw_mb": total_raw_fleet / (1024.0 * 1024.0),
        "total_bgtd_fleet_mb": total_bgtd_fleet / (1024.0 * 1024.0),
        "fleet_saved_pct": fleet_saved_pct,
        "standalone_pack_ms": standalone_pack_ms,
        "avg_pack_ms": sum(pack_times_ms) / len(pack_times_ms),
        "avg_restore_ms": sum(restore_times_ms) / len(restore_times_ms),
        "tamper_rejected": tamper_rejected,
        "audit_verified": bool(receipt.get("roundtrip_verified")),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="BAGUET 1.0 LoRA Differential Checkpoints (.bgtd) Demo")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--sparsity", type=float, default=0.02)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    res = build_base_and_lora_deltas(dim=args.dim, sparsity=args.sparsity, num_runs=args.runs)
    print(f"Base checkpoint (4x {res['dim']}x{res['dim']} FP16): {res['raw_mb']:.2f} MB raw | {res['standalone_mb']:.2f} MB standalone .bgtt ({res['standalone_pack_ms']:.2f} ms)")
    print(f"Mean .bgtd delta ({res['sparsity']*100:.1f}% adapted): {res['avg_delta_mb']:.3f} MB ({res['reduction_pct']:.2f}% smaller, {res['ratio_x']:.1f}x ratio)")
    print(f"{res['num_runs']}-run storage: {res['total_raw_mb']:.2f} MB raw -> {res['total_bgtd_fleet_mb']:.2f} MB (1 base + {res['num_runs']} .bgtd, {res['fleet_saved_pct']:.2f}% saved)")
    print(f"Latency: {res['avg_pack_ms']:.2f} ms delta pack | {res['avg_restore_ms']:.2f} ms exact restore")
    print(f"Checks: SHA-256 bit-exact (max_abs_error == 0.0) | Tamper rejected={res['tamper_rejected']} | Audit verified={res['audit_verified']}")


if __name__ == "__main__":
    main()
