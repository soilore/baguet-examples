<p align="left">
  <img src="../assets/baguet-icon-logo.png" alt="BAGUET Icon" height="32" />
  <img src="../assets/baguet-text-logo.png" alt="BAGUET" height="20" />
</p>

# [02] Long-Context KV-Cache Offloader & Online Flash-SDPA (BAGUET 1.0)

Reproducible benchmark demonstrating **100% lossless, bit-exact KV-Cache offloading** for 64K-token Transformer inference windows without lossy quantization.

## Problem

Long-context LLM inference frequently hits RAM/VRAM walls due to KV-Cache residency before model weights exhaust memory. Traditional archive codecs (`zstd`, `lz4`) require full decompression before compute, while lossy quantization introduces numerical drift.

## What This Example Verifies

1. Offloads **65,536 tokens** (`64 blocks x 1,024 tokens`, FP16 K/V tensors) via `baguet_sdk.ai.BaguetKVCacheOffloader`.
2. Achieves **>85% RAM saved** (verified at **91.59% RAM saved / 11.89x** on the 64K-token workload: 128.00 MB raw -> 10.77 MB compressed resident).
3. Verifies **bit-exact SHA-256 restoration** (`max_abs_error == 0.0`) on offloaded KV blocks.
4. Executes **online Flash-SDPA attention** directly over compressed blocks via `attention_on_offloaded_blocks` with `< 1e-4` numerical error (verified at `1.90e-07`, `4.53 ms` p50).

## Run Locally

```bash
pip install baguet numpy
python kv_cache_offload_demo.py --tokens 65536 --head-dim 512
```

## Licensing & Resources

- **Runtime:** 100% offline, zero phone-home.
- **License:** Baguet EULA-1.0 // Free Public Decompression (free and perpetual public decompression and verification). Plans: Community (Free), Pro, Growth, Enterprise.
- **Documentation & Pricing:** [baguet.soilore.com](https://baguet.soilore.com/?utm_source=github_examples&utm_medium=organic&utm_campaign=moat_kv&utm_content=ex-02)
- **Live Interactive Space:** [huggingface.co/spaces/soilore/baguet-ai-showcase](https://huggingface.co/spaces/soilore/baguet-ai-showcase)
