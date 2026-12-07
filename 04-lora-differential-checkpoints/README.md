# [04] Base-Bound LoRA Differential Checkpoints (`.bgtd`)

This reproducible example demonstrates bit-exact differential checkpoint storage for LoRA fine-tuning runs using **BAGUET 1.0** (`baguet>=1.0`), eliminating redundant copies of base Transformer weights across experiments while enforcing fail-closed SHA-256 base verification.

## Verified Benchmark Output (`4 x 1024x1024` FP16 layers, `2.0%` adapted weights)

| Metric | Measured Result |
| :--- | :--- |
| **Raw FP16 Base Checkpoint** | `8.00 MB` per run (`24.00 MB` for `3` full copies) |
| **Standalone Base `.bgtt` Archive** | `6.76 MB` (`794.78 ms` pack) |
| **Mean Differential `.bgtd` Delta** | `0.274 MB` (`96.58%` smaller, `29.2x` ratio) |
| **3-Run Total Storage (`1` Base + `3` Deltas)** | `7.58 MB` (`68.42%` fleet reduction vs. raw) |
| **Exact Restoration Latency** | `27.52 ms` mean roundtrip |
| **Base Integrity & Tamper Resistance** | Bit-exact SHA-256 (`max_abs_error == 0.0`), fail-closed on 1-bit base mutation |

## Quickstart

```bash
pip install baguet numpy
python lora_delta_demo.py --dim 1024 --sparsity 0.02 --runs 3
```

## Related Resources

- **Interactive Kaggle Notebook:** [baguet-1-0-lora-differential-checkpoints-bgtd](https://www.kaggle.com/code/soiloretech/baguet-1-0-lora-differential-checkpoints-bgtd)
- **Live Hugging Face Space:** [soilore/baguet-ai-showcase](https://huggingface.co/spaces/soilore/baguet-ai-showcase)
- **Technical Guide:** [baguet.soilore.com/legal/guide](https://baguet.soilore.com/legal/guide?utm_source=github_examples&utm_medium=organic&utm_campaign=moat_ft&utm_content=ex-04)
