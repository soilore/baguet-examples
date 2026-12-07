<p align="left">
  <img src="assets/baguet-icon-logo.png" alt="BAGUET Icon" height="36" />
  <img src="assets/baguet-text-logo.png" alt="BAGUET" height="24" />
</p>

# BAGUET 1.0 Examples — Compute on Compressed Memory (100% Lossless, Bit-Exact)

Official reproducible examples for **BAGUET 1.0** (`baguet>=1.0`), demonstrating deterministic, **100% lossless, bit-exact** AI memory and compute workflows.

Every example in this repository is executed and verified end-to-end against the public `baguet` Python SDK before publication.

---

## Quick Setup

```bash
pip install baguet numpy
```

## Example Catalog

| # | Directory | Workload & Moat | Verification |
| :--- | :--- | :--- | :--- |
| `[01]` | [`01-real-ai-6-act-showcase/`](./01-real-ai-6-act-showcase/) | SafeTensors `.bgtt` + `BaguetCompressedLinear`, 1M RAG Zero-Unpack (`100% Recall@10`), 64K KV-Cache Flash-SDPA, Domain Prior, Differential LoRA Deltas (`.bgtd`) + Ed25519 Audit (`BGTR-AUDIT-1.0`), and Multimodal Bijective Lossless Codecs (`RGB + PCM16`) | Bit-exact (`max_abs_error == 0.0`) |
| `[02]` | [`02-long-context-kv-cache-offload/`](./02-long-context-kv-cache-offload/) | 64K-Token Long-Context KV-Cache Offloader (`>85%` RAM saved) + Online Flash-SDPA (`<1e-4` error) | Bit-exact SHA-256 restore (`max_abs_error == 0.0`) |
| `[03]` | [`03-zero-unpack-rag-vector-search/`](./03-zero-unpack-rag-vector-search/) | Sub-Linear Zero-Unpack RAG Vector Search (`78.37%` active RAM saved, `91.2%` blocks pruned, `8.83 ms` p50, `100% Recall@10`) | Bit-exact SHA-256 (`max_abs_error == 0.0`) |
| `[04]` | [`04-lora-differential-checkpoints/`](./04-lora-differential-checkpoints/) | Base-Bound LoRA Differential Checkpoints (`.bgtd`, `96.58%` smaller / `29.2x` ratio, `27.52 ms` exact restore, `68.42%` 3-run savings) | Bit-exact SHA-256 (`max_abs_error == 0.0`) & fail-closed tamper rejection |

---

## Official Resources

- **SDK Repository:** [github.com/soilore/baguet](https://github.com/soilore/baguet)
- **Interactive Live Space:** [huggingface.co/spaces/soilore/baguet-ai-showcase](https://huggingface.co/spaces/soilore/baguet-ai-showcase)
- **Hugging Face Model & Artifacts:** [huggingface.co/soilore/baguet-compute-on-compressed-memory](https://huggingface.co/soilore/baguet-compute-on-compressed-memory)
- **Kaggle Dataset & Notebook:** [kaggle.com/datasets/soiloretech/baguet-compute-on-compressed-memory](https://www.kaggle.com/datasets/soiloretech/baguet-compute-on-compressed-memory)
- **Website, Studio & Documentation:** [baguet.soilore.com](https://baguet.soilore.com/?utm_source=github_examples&utm_medium=organic&utm_campaign=catalog)
