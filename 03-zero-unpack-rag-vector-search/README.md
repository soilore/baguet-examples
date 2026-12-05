# [03] Sub-Linear Zero-Unpack RAG Vector Search (100% Recall@10)

This reproducible example demonstrates exact Top-10 cosine retrieval directly over compressed FP16 embedding shards using **BAGUET 1.0** (`baguet>=1.0`), without unpacking the full embedding matrix into RAM.

## Verified Benchmark Output (`200,000` FP16 vectors, `dim=128`)

| Metric | Measured Result |
| :--- | :--- |
| **Raw FP16 Matrix RAM** | `48.83 MB` |
| **BAGUET Active Search Index** | `10.56 MB` (`78.37%` active RAM saved) |
| **Compressed `.bgt` Archive** | `8.45 MB` (`5.78x` lossless ratio) |
| **Sub-Linear Block Pruning** | `91.2%` of blocks skipped without unpacking |
| **Top-10 Cosine Query Latency** | `8.83 ms` p50 |
| **Exact Recall@10 vs. FP32 Ground Truth** | `100.0%` |
| **Shard Integrity Check** | Bit-exact SHA-256 (`max_abs_error == 0.0`) |

## Quickstart

```bash
pip install baguet numpy
python rag_zero_unpack_demo.py --vectors 200000 --dim 128 --queries 10
```

## Related Resources

- **Interactive Kaggle Notebook:** [baguet-1-0-zero-unpack-rag-vector-search](https://www.kaggle.com/code/soiloretech/baguet-1-0-zero-unpack-rag-vector-search)
- **Live Hugging Face Space:** [soilore/baguet-ai-showcase](https://huggingface.co/spaces/soilore/baguet-ai-showcase)
- **Technical Guide:** [baguet.soilore.com/legal/guide](https://baguet.soilore.com/legal/guide?utm_source=github_examples&utm_medium=organic&utm_campaign=moat_rag&utm_content=ex-03)
