<p align="left">
  <img src="../assets/baguet-icon-logo.png" alt="BAGUET Icon" height="28" />
  <img src="../assets/baguet-text-logo.png" alt="BAGUET" height="18" />
</p>

# [01] Real-World AI 6-Act Showcase

Standalone benchmark proving BAGUET 1.0 **Compute on Compressed Memory** across six production AI workloads with 100% lossless bit-exact restoration:

1. **Act 1 — LLM Weights: SafeTensors Selective `mmap` (`.bgtt`) & `BaguetCompressedLinear`**
2. **Act 2 — Sub-Linear RAG Vector Search (1M-Scale Zero-Unpack, `100% Recall@10`)**
3. **Act 3 — Long-Context KV-Cache Offloader & Online Flash-SDPA**
4. **Act 4 — Domain Prior Compression (`.bgtpr`)**
5. **Act 5 — Differential LoRA Fine-Tuning Deltas (`.bgtd`) + Progressive (`.bgtp`) + Ed25519 Audit (`BGTR-AUDIT-1.0`)**
6. **Act 6 — Multimodal Bijective Lossless Codecs (`RGB Image` + `PCM16 Audio`)**

## Run

```bash
pip install baguet numpy
python quickstart.py --real-ai-showcase
```
