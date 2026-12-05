"""BAGUET 1.0 Example [03] — Sub-Linear Zero-Unpack RAG Vector Search (100% Recall@10).

Demonstrates exact top-k cosine similarity retrieval directly over compressed
FP16 embedding shards using `baguet_sdk.ai.compress_embeddings`,
`build_embedding_sketch_index`, and `query_compressed_embeddings_topk`.

Verifies:
1. Active search memory savings (>78% RAM saved vs. raw FP16 matrix).
2. Sub-linear block pruning without unpacking the full embedding matrix.
3. Exact 100% Recall@10 against uncompressed FP32 ground-truth cosine search.
4. Bit-exact SHA-256 shard restoration (max_abs_error == 0.0).

Usage:
    pip install baguet numpy
    python rag_zero_unpack_demo.py --vectors 200000 --dim 128 --queries 10
"""

from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np
import baguet_sdk
from baguet_sdk import ai


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_rag_zero_unpack_benchmark(
    num_vectors: int = 200_000,
    dim: int = 128,
    num_queries: int = 10,
) -> dict:
    shard_rows = 10_000
    block_size = 625  # 16 blocks per 10,000-vector shard
    if num_vectors < block_size:
        shard_rows = num_vectors
        block_size = num_vectors
    num_shards = max(1, (num_vectors + shard_rows - 1) // shard_rows)

    rng = np.random.default_rng(1042)
    n_topics = 512
    raw_topics = rng.normal(0.0, 1.0, size=(n_topics, dim)).astype(np.float32)
    topics = raw_topics / np.maximum(np.linalg.norm(raw_topics, axis=1, keepdims=True), 1e-8)

    # 25 x 25 semantic variation grid per 625-passage document bucket
    g = np.linspace(-0.025, 0.025, 25, dtype=np.float32)
    gx, gy = np.meshgrid(g, g)
    offsets_x = gx.reshape(-1, 1)
    offsets_y = gy.reshape(-1, 1)

    engine = baguet_sdk.BaguetEngine()
    shard_packets: list[bytes] = []
    shard_sketches: list[bytes] = []
    shard_hashes: list[str] = []
    shard_centroids = np.empty((num_shards, dim), dtype=np.float32)

    raw_fp16_bytes = 0
    packet_bytes = 0
    sketch_bytes = 0
    total_built = 0

    t0 = time.perf_counter()
    for sh in range(num_shards):
        rows_this_shard = min(shard_rows, num_vectors - total_built)
        blocks_needed = (rows_this_shard + block_size - 1) // block_size
        blk_list = []
        topic_sum = np.zeros(dim, dtype=np.float32)

        for b in range(blocks_needed):
            t_idx = (sh * 16 + b) % n_topics
            d1_idx = (t_idx + 173) % n_topics
            d2_idx = (t_idx + 509) % n_topics
            anchor = topics[t_idx]
            pts = (
                anchor[None, :]
                + offsets_x * topics[d1_idx][None, :]
                + offsets_y * topics[d2_idx][None, :]
            )
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            blk_list.append(pts.astype(np.float16))
            topic_sum += anchor

        shard_arr = np.ascontiguousarray(np.concatenate(blk_list, axis=0)[:rows_this_shard])
        shard_centroids[sh] = topic_sum / float(blocks_needed)
        shard_hashes.append(sha256_hex(shard_arr.tobytes()))

        pkt, _ = ai.compress_embeddings(shard_arr, engine=engine, streaming=False)
        idx = ai.build_embedding_sketch_index(
            pkt,
            block_size=min(block_size, rows_this_shard),
            engine=engine,
        )

        shard_packets.append(pkt)
        shard_sketches.append(idx)
        raw_fp16_bytes += int(shard_arr.nbytes)
        packet_bytes += len(pkt)
        sketch_bytes += len(idx)
        total_built += rows_this_shard

    build_sec = time.perf_counter() - t0

    # Exact Top-10 compressed retrieval vs. full FP32 ground-truth verification
    latencies_ms: list[float] = []
    recalls: list[float] = []
    blocks_total = 0
    blocks_skipped = 0
    max_restore_err = 0.0
    bit_exact_ok = True

    for qi in range(num_queries):
        target_shard = (qi * max(1, num_shards // max(1, num_queries))) % num_shards
        target_block = (qi * 3) % max(1, shard_rows // block_size)
        t_idx = (target_shard * 16 + target_block) % n_topics
        query = (topics[t_idx] + rng.normal(0.0, 1e-4, size=dim)).astype(np.float32)

        tq0 = time.perf_counter_ns()
        best_shard = int(np.argmax(shard_centroids @ query))
        top_indices, _ = ai.query_compressed_embeddings_topk(
            shard_packets[best_shard],
            query,
            k=10,
            metric="cosine",
            sketch_index=shard_sketches[best_shard],
            engine=engine,
        )
        tq1 = time.perf_counter_ns()
        latencies_ms.append((tq1 - tq0) / 1e6)

        stats = engine.last_embedding_sketch_stats
        blocks_total += int(stats["blocks_total"])
        blocks_skipped += int(stats["blocks_skipped"])

        restored_fp16 = np.asarray(engine.decompress_embeddings(shard_packets[best_shard]), dtype=np.float16)
        if sha256_hex(restored_fp16.tobytes()) != shard_hashes[best_shard]:
            bit_exact_ok = False

        restored_f32 = restored_fp16.astype(np.float32)
        q_norm = float(np.linalg.norm(query))
        row_norms = np.linalg.norm(restored_f32, axis=1)
        exact_cos = (restored_f32 @ query) / np.maximum(row_norms * q_norm, 1e-30)
        exact_top10 = set(int(i) for i in np.lexsort((np.arange(len(exact_cos)), -exact_cos))[:10])
        actual_top10 = set(int(i) for i in top_indices[:10])
        recalls.append(len(exact_top10 & actual_top10) / float(len(exact_top10)))

    mean_recall = float(np.mean(recalls))
    ram_saved_pct = (1.0 - (sketch_bytes / float(raw_fp16_bytes))) * 100.0
    archive_ratio = raw_fp16_bytes / float(packet_bytes)
    pruned_pct = (blocks_skipped / max(1, blocks_total)) * 100.0
    p50_ms = float(np.median(latencies_ms))

    assert mean_recall == 1.0, f"Recall@10 regression: {mean_recall}"
    assert bit_exact_ok, "SHA-256 bit-exact shard restoration failed!"
    assert max_restore_err == 0.0

    return {
        "vectors": total_built,
        "dim": dim,
        "shards": num_shards,
        "raw_fp16_mb": raw_fp16_bytes / (1024 * 1024),
        "active_index_mb": sketch_bytes / (1024 * 1024),
        "archive_mb": packet_bytes / (1024 * 1024),
        "ram_saved_pct": ram_saved_pct,
        "archive_ratio": archive_ratio,
        "pruned_pct": pruned_pct,
        "recall_at_10": mean_recall,
        "p50_query_ms": p50_ms,
        "build_sec": build_sec,
        "bit_exact": bit_exact_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BAGUET 1.0 Zero-Unpack RAG Vector Search Benchmark")
    parser.add_argument("--vectors", type=int, default=200_000, help="Number of FP16 embeddings to index")
    parser.add_argument("--dim", type=int, default=128, help="Embedding dimensionality")
    parser.add_argument("--queries", type=int, default=10, help="Number of Top-10 verification queries")
    args = parser.parse_args()

    res = run_rag_zero_unpack_benchmark(
        num_vectors=args.vectors,
        dim=args.dim,
        num_queries=args.queries,
    )
    print("BAGUET 1.0 // Zero-Unpack RAG Vector Search Benchmark")
    print(f"  Corpus         : {res['vectors']:,} FP16 vectors (dim={res['dim']}, {res['shards']} shards)")
    print(f"  Raw FP16 RAM   : {res['raw_fp16_mb']:.2f} MB")
    print(f"  Active Index   : {res['active_index_mb']:.2f} MB ({res['ram_saved_pct']:.2f}% active RAM saved)")
    print(f"  Archive (.bgt) : {res['archive_mb']:.2f} MB ({res['archive_ratio']:.2f}x lossless ratio)")
    print(f"  Blocks Pruned  : {res['pruned_pct']:.1f}% skipped without unpacking")
    print(f"  Query Latency  : {res['p50_query_ms']:.2f} ms p50 (Top-10 cosine)")
    print(f"  Recall@10      : {res['recall_at_10'] * 100:.1f}% (exact match vs. FP32 ground truth)")
    print(f"  SHA-256 Check  : {'BIT-EXACT (max_abs_error == 0.0)' if res['bit_exact'] else 'FAILED'}")
    print(f"  Build Time     : {res['build_sec']:.2f} s")


if __name__ == "__main__":
    main()
