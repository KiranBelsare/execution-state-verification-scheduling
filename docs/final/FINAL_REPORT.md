# Execution-State-Aware Verification Scheduling for Neural Network Inference Under Activation Faults

Capstone report and research manuscript draft

## Abstract

Verifying every neural-network inference by replay adds computation. This
project tests whether execution-state information or observable output
statistics can prioritize verification under a fixed replay budget during
controlled activation faults. We implemented a PyTorch fault-injection and
trusted-replay framework, reproduced historical CUDA experiments, and evaluated
both offline risk models and runtime-observable rankings. In the primary
matched-budget CUDA experiment, each policy replayed half the candidates
from 2,112 injections per model. Output-deviation ranking left 0% observed
weighted residual harm on ResNet-18 and 18.83% on MobileNetV3-small, compared
with 62.50% and 51.43% for random ranking. MobileNet exceeded the 10%
per-model target. The results motivate model-specific evaluation and
demonstrate the limits of transferring a fixed replay budget across models.

## Research question and contribution

Which information helps prioritize inference verification, and what harm
remains when the replay budget is fixed? The project contributes a modular
evaluation framework, controlled baseline comparisons, and reproducibility
artifacts spanning legacy validation, offline scoring, and prospective
replay. The evaluation distinguishes clean-reference features available
to an offline study from observed logits available to a runtime ranker.
A software-injected transient activation fault is the unit of intervention.
The methodology assumes an independent trusted replay when selected.

## Implementation and measurement

The V2 adapters identify eligible activation sites, validate checkpoint
digests and model inputs, and run scoped hooks for logical activation-bit
flips. The fault criteria include prediction change, nonfinite logits, or
logit disturbance reaching either the absolute threshold of 2 or relative
threshold of 0.2. Fault sampling deliberately enriches selected bit groups.
Weighted residual harm divides the weighted sum of harmful outcomes remaining
after the policy by the weighted sum of original harms. Raw misses count
observed events, so raw and weighted fractions can differ.

The historical CUDA run reproduced EXP_001–007 on an RTX 3050 Laptop GPU
with CUDA 12.8 at batch size 64. The first pipeline reproduced 94.6% clean
accuracy and 39 harms in 2,000 injections. The rigorous pipeline reproduced
107 harms in 4,000 injections. Both FP16 and BF16 software-injection
campaigns completed at 160 injections each. A separate Windows smoke run
verified the portable installer and passed 116 tests.
[GPU evidence audit](../../evidence/final/gpu-audit.json) ·
[Legacy methods](../METHODS_AND_METRICS.md)

## Offline policy study

The locked independent CPU CIFAR-10 campaign used 350 inputs and 5,600
injections, with 369 observed harms. The protocol fixed thresholds on the
development split before the independent test. Static-plus-clean-state
scoring left 3.01% weighted residual harm at 78.29% of verify-all replay
cost. Static scoring left 6.62% at 79.38% of verify-all replay cost. The
static policy left 25.29% residual harm on ResNet-18 alone, demonstrating
why pooled reporting can conceal a model-specific failure. Feature
acquisition and scoring were outside those replay-cost figures.
[Offline protocol and results](../V2_FOLLOW_UP.md)

## Primary matched-budget CUDA study

The runtime comparison evaluated two checkpoint-pinned classifiers
on the same 264-image CIFAR-10 slice. Eight faults per image yielded 2,112
injections per model. A separate 80-image reference slice supplied
per-logit medians and median absolute deviations. The output-deviation
ranker scored the largest normalized deviation among observed logits.
Each budgeted policy replayed 16 of 32 candidates in each of 66 windows
per model. Verify-all replayed every candidate.

| Model | Policy | Observed harms missed | Weighted residual harm | Instrumented mean ms per candidate |
| --- | --- | ---: | ---: | ---: |
| ResNet-18 | Verify all | 0 / 56 | 0.00% | 33.55 |
| ResNet-18 | Random | 35 / 56 | 62.50% | 18.06 |
| ResNet-18 | Confidence | 54 / 56 | 96.43% | 18.26 |
| ResNet-18 | Output deviation | 0 / 56 | 0.00% | 18.13 |
| MobileNetV3-small | Verify all | 0 / 208 | 0.00% | 92.57 |
| MobileNetV3-small | Random | 107 / 208 | 51.43% | 73.31 |
| MobileNetV3-small | Confidence | 78 / 208 | 40.11% | 72.79 |
| MobileNetV3-small | Output deviation | 54 / 208 | 18.83% | 72.15 |

Exploratory paired bootstrapping used 5,000 resamples of whole decision
windows, preserving pairing across policies. On MobileNet, the improvement
in weighted residual harm over random was 32.61 percentage points
(95% percentile interval 25.18–39.95), and over confidence was 21.28
points (11.54–30.82). These intervals describe the recorded benchmark
and were computed after the run. The observed zero misses on ResNet-18
cannot establish a zero population miss rate. The measured time includes
instrumented inference, amortized ranking and replay handling. It excludes
buffering and queue wait.
[Recomputed outcomes and intervals](../../evidence/final/gpu-audit.json) ·
[Runtime instrumentation](../V2_RUNTIME_VALIDATION.md)

## Secondary validation and limitations

Trained pilots cover image, text, speech, time-series, and tabular inputs.
They establish that the pipeline can handle several input and model families.
Risk-policy transfer and cross-device portability require stronger independent
studies. The fixed confidence-only CPU policy missed 31 of 74 harms.
An exploratory output-distribution screen barely distinguished CIFAR-10
from CIFAR-100. The project has one verified GPU setup and uses injected
logical faults and trusted replay. Quantized INT8 graph validation,
hardware-originated faults, queue-aware runtime latency, and independent
replication of the 10% harm constraint remain open.

## Conclusion

Output deviation is promising as a replay-ranking signal under the tested
fault distribution and budget. Its benefit is model-dependent. A useful
ranking and a policy meeting a harm limit are distinct experimental
outcomes. The MobileNet result motivates a separately validated policy
for each model before setting operational budgets.

## Reproducibility and submission

The GPU full run used `b3d33a7`; the installer smoke run used `1e3c845`.
Keep the original ZIPs with the project records. The audit script compares
source and artifact hashes and recomputes the matched-budget tables.
The public summary excludes personal paths from the submitted archives.

```bash
python -m scripts.audit_v2_report_evidence --full laptop-full.zip --smoke laptop-smoke-windows-fix.zip --output gpu-audit-local.json
```

Before submission, add the team's author and affiliation details, select
a venue, verify every bibliography entry, apply the required template,
and agree on how reviewers will receive the raw archives. For stronger
generalization claims, independently replicate the experiment with a
fresh test slice and another device before updating the conclusions.
[GPU handoff](../V2_GPU_HANDOFF.md) ·
[Publication checklist](PUBLICATION_CHECKLIST.md)
