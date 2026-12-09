---
title: Execution-State-Aware Verification Scheduling
subtitle: Neural network inference under activation faults
---

# Research question

- Can we prioritize replay when only part of the workload can be verified?
- Can the same budget meet a harm target for two different models?
- Compare both ranking quality and per-model residual harm.

# Experimental design

- PyTorch activation hooks apply a controlled logical bit flip.
- Score harm against clean reference logits.
- Recompute selected inferences using trusted replay.
- Weight outcomes to account for the bit sampling design.

# Baseline validation

- RTX 3050 Laptop GPU, CUDA 12.8.
- EXP_001–007 reran at historical batch size 64.
- Reproduced 39 harms in 2,000 injections and 107 in 4,000.
- Windows smoke after the installer fix passed 116 tests.

# Offline findings

- Independent CPU study with 350 inputs and 5,600 injections.
- Static plus clean state left 3.01% weighted residual harm.
- Measured replay cost was 78.29% of verify-all.
- Static scoring left 25.29% harm on ResNet-18 alone.

# Matched-budget GPU experiment

- ResNet-18 and MobileNetV3-small on 264 CIFAR-10 images each.
- 2,112 faults per model, grouped into 66 windows.
- Ranked policies replay 16 of 32 candidates in every window.
- Compare random, confidence and output deviation with verify-all.

# Weighted residual harm

| Policy | ResNet-18 | MobileNet |
| --- | ---: | ---: |
| Verify all | 0.00% | 0.00% |
| Random at 50% | 62.50% | 51.43% |
| Confidence at 50% | 96.43% | 40.11% |
| Output deviation at 50% | 0.00% | 18.83% |

# Interpretation

- MobileNet missed 54 of 208 harms and exceeded the 10% target.

- Output deviation ranked best at the tested budget on both models.
- The same replay budget produced different outcomes by model.
- Zero observed misses on ResNet is bounded by the experiment's sample.
- Measured timing excluded queueing and buffering.

# Next experiment

- Declare per-model acceptance criteria before testing.
- Use new held-out inputs and an independent GPU setup.
- Measure end-to-end latency at equal replay budgets.
- Test the fallback under distribution shift.

# Evidence

- Final report and GPU audit are in the repository.
- Historical, offline, and prospective results are stored separately.
- Keep both verified GPU archives with the submission materials.
