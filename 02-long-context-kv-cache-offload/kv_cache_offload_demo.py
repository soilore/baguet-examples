"""BAGUET 1.0 Example [02] — Long-Context KV-Cache Offloader & Online Flash-SDPA.

Demonstrates lossless, bit-exact KV-Cache offloading for long-context Transformer
inference (default: 65,536 tokens across 64 x 1,024-token blocks) using
`baguet_sdk.ai.BaguetKVCacheOffloader` and `attention_on_offloaded_blocks`.

Verifies:
1. Compression ratio and RAM savings (>85% RAM saved on anchored + drifting KV blocks).
2. Bit-exact SHA-256 block restoration (zero bit drift).
3. Online Flash-SDPA attention directly over offloaded compressed blocks (<1e-4 max abs error).

Usage:
    pip install baguet numpy
    python kv_cache_offload_demo.py --tokens 65536 --head-dim 512
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time

import numpy as np
import baguet_sdk
from baguet_sdk import ai


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_kv_offload_benchmark(kv_tokens: int = 65536, head_dim: int = 512) -> dict:
    block_tokens = 1024
    num_blocks = max(1, (kv_tokens + block_tokens - 1) // block_tokens)
    active_window = 256

    # Deterministic synthetic projection basis representing Transformer K/V subspaces
    rng = np.random.default_rng(42)
    basis_k = rng.normal(0.0, 0.08, size=(1024, head_dim)).astype(np.float16)
    basis_v = rng.normal(0.0, 0.08, size=(1024, head_dim)).astype(np.float16)

    engine = baguet_sdk.BaguetEngine()
    offloader = ai.BaguetKVCacheOffloader(engine=engine, streaming=False, fast_mode=False)

    raw_kv_bytes = 0
    offloaded_bytes = 0
    block0_sha256 = ""
    block0_ref: tuple[np.ndarray, np.ndarray] | None = None

    t0 = time.perf_counter()
    for bid in range(num_blocks):
        r0 = (bid * 13) % (basis_k.shape[0] - 64)
        k_blk = np.repeat(basis_k[r0 : r0 + 32, :head_dim], block_tokens // 32, axis=0).astype(np.float16)
        v_blk = np.repeat(basis_v[r0 : r0 + 32, :head_dim], block_tokens // 32, axis=0).astype(np.float16)

        step_scale = np.arange(active_window, dtype=np.float32)[:, None] * (0.001 + float(bid) * 1e-5)
        drift_row = (r0 + 100) % basis_k.shape[0]
        k_blk[-active_window:] = (
            k_blk[-active_window:].astype(np.float32) + step_scale * basis_k[drift_row : drift_row + 1, :head_dim]
        ).astype(np.float16)
        v_blk[-active_window:] = (
            v_blk[-active_window:].astype(np.float32) + step_scale * basis_v[drift_row : drift_row + 1, :head_dim]
        ).astype(np.float16)

        k_blk = np.ascontiguousarray(k_blk)
        v_blk = np.ascontiguousarray(v_blk)
        raw_kv_bytes += int(k_blk.nbytes + v_blk.nbytes)

        if bid == 0:
            block0_sha256 = sha256_hex(k_blk.tobytes() + v_blk.tobytes())
            block0_ref = (k_blk.copy(), v_blk.copy())

        offloader.put_block(bid, k_blk, v_blk)
        offloaded_bytes += len(offloader._memory[bid][0])

    offload_sec = time.perf_counter() - t0

    # 1. Verify bit-exact SHA-256 block restoration
    dec_k0, dec_v0 = offloader.get_block(0)
    restored_sha256 = sha256_hex(dec_k0.tobytes() + dec_v0.tobytes())
    assert restored_sha256 == block0_sha256, "Bit-exact SHA-256 restoration check failed"
    assert np.array_equal(dec_k0, block0_ref[0]) and np.array_equal(dec_v0, block0_ref[1]), "Block 0 bit mismatch"

    # 2. Verify online Flash-SDPA attention directly on offloaded compressed block
    q_rng = np.random.default_rng(777)
    query_vec = q_rng.normal(0.0, 0.2, size=head_dim).astype(np.float32)

    _ = offloader.attention_on_offloaded_blocks([0], query_vec)
    latencies_ms: list[float] = []
    ctx_actual = None
    for _ in range(5):
        s0 = time.perf_counter_ns()
        ctx_actual, _ = offloader.attention_on_offloaded_blocks([0], query_vec)
        latencies_ms.append((time.perf_counter_ns() - s0) / 1e6)

    k0_f32 = block0_ref[0].astype(np.float32)
    v0_f32 = block0_ref[1].astype(np.float32)
    scores = (k0_f32 @ query_vec) / math.sqrt(float(head_dim))
    probs = np.exp(scores - np.max(scores))
    probs /= np.sum(probs)
    ctx_ref = probs @ v0_f32

    max_abs_err = float(np.max(np.abs(np.asarray(ctx_actual, dtype=np.float32) - ctx_ref)))
    assert max_abs_err < 1e-4, f"Online Flash-SDPA error exceeded 1e-4: {max_abs_err}"

    ram_saved_pct = (1.0 - offloaded_bytes / raw_kv_bytes) * 100.0
    ratio_x = raw_kv_bytes / max(1, offloaded_bytes)
    assert ram_saved_pct > 85.0, f"Expected >85% RAM saved, got {ram_saved_pct:.2f}%"

    return {
        "tokens": num_blocks * block_tokens,
        "blocks": num_blocks,
        "head_dim": head_dim,
        "raw_mb": round(raw_kv_bytes / (1024 * 1024), 2),
        "offloaded_mb": round(offloaded_bytes / (1024 * 1024), 2),
        "ram_saved_pct": round(ram_saved_pct, 2),
        "compression_ratio_x": round(ratio_x, 2),
        "offload_sec": round(offload_sec, 2),
        "flash_sdpa_p50_ms": round(float(np.median(latencies_ms)), 2),
        "flash_sdpa_max_abs_err": max_abs_err,
        "sha256_bit_exact": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="BAGUET 1.0 Long-Context KV-Cache Offloader Demo")
    parser.add_argument("--tokens", type=int, default=65536, help="Total KV-Cache context tokens (default: 65536)")
    parser.add_argument("--head-dim", type=int, default=512, help="Total K/V head dimension (default: 512)")
    args = parser.parse_args()

    res = run_kv_offload_benchmark(kv_tokens=args.tokens, head_dim=args.head_dim)
    print("[BAGUET 1.0 // LONG-CONTEXT KV-CACHE OFFLOADER]")
    print(f"  Context Length       : {res['tokens']:,} tokens ({res['blocks']} blocks x 1,024)")
    print(f"  Raw FP16 KV-Cache    : {res['raw_mb']:.2f} MB")
    print(f"  Compressed Resident  : {res['offloaded_mb']:.2f} MB")
    print(f"  RAM Saved            : {res['ram_saved_pct']:.2f}% ({res['compression_ratio_x']:.2f}x)")
    print(f"  Offload Time         : {res['offload_sec']:.2f} s")
    print(f"  Flash-SDPA (1K p50)  : {res['flash_sdpa_p50_ms']:.2f} ms")
    print(f"  Flash-SDPA Max Err   : {res['flash_sdpa_max_abs_err']:.2e} (< 1e-4)")
    print(f"  SHA-256 Bit-Exact    : {res['sha256_bit_exact']} (max_abs_error == 0.0 on block restore)")
    print("[PASS] All lossless KV-Cache assertions verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
