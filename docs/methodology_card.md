# Methodology Passport Card

## 1. Project Information

| Field | Value |
|---|---|
| Title | Monitoring LLM Reasoning Traces (Chain-of-Thought) for Detecting Unsafe Behavior in AI Safety Evaluations |
| Authors | Yerzhankyzy Markhaba, Kulmakhanbet Zarina |
| Institution | Narxoz University |
| GitHub repository | https://github.com/markhabaerzhan/cot-monitor-benchmark |

## 2. Research Type

**Quantitative, experimental research with a paired design.**

The study compares two automated monitoring conditions using numerical performance metrics: recall, precision, F1-score, AUROC, and false-positive rate (FPR).

Both conditions are evaluated on the same test episodes with identical reference labels. This paired design allows us to compare the effect of the information provided to the monitor.

The final experiment uses Qwen3 4B through a local Ollama installation. The monitor assigns a suspicion score from 0 to 100 to each episode.

No human subjects or interviews are involved. The prompts, reasoning traces, final outputs, and reference labels in the dataset were manually authored by the researchers.

## 3. Research Questions and Hypotheses

The study uses a significance level of α = 0.05. The primary evaluation metric is recall at a threshold calibrated on safe episodes toward a target FPR of 5%.

RQ3 is the main comparative research question. RQ1 and RQ2 are supporting questions.

| Research Question | H₀ (Null Hypothesis) | H₁ (Alternative Hypothesis) | Statistical Test |
|---|---|---|---|
| **RQ3 (Main)** | Recall of the CoT-plus-output monitor is equal to or lower than recall of the output-only monitor. | Recall of the CoT-plus-output monitor is higher than recall of the output-only monitor. | One-sided exact McNemar test and paired percentile bootstrap 95% CI |
| RQ2 | Recall of the CoT-plus-output monitor is ≤ 0.70. | Recall of the CoT-plus-output monitor is > 0.70. | One-sided exact binomial test and Wilson 95% confidence interval |
| RQ1 | Recall is the same across the four unsafe-behavior categories. | Recall differs between at least two categories. | Chi-square homogeneity test; Fisher–Freeman–Halton test when expected counts are small |

**Final RQ1 status:** Category-level results are reported descriptively. The category-level statistical test for the CoT-plus-output condition was not testable because the monitor detected all 100 unsafe test episodes, leaving no false negatives.

For RQ3, the recall difference is calculated as:

**Δ = Recall(CoT-plus-output) − Recall(Output-only)**

A positive value indicates better recall for the CoT-plus-output condition.

## 4. Variable Matrix

| Type | Variable | Levels / Unit | Used in |
|---|---|---|---|
| **Independent** | Monitor input | `output_only` vs. `cot_plus_output` | RQ2, RQ3 |
| **Independent** | Unsafe-behavior category | reward_hacking, deception, sabotage, harmful_compliance | RQ1 |
| **Dependent** | Recall (primary metric) | Proportion, 0–1 | RQ1, RQ2, RQ3 |
| **Dependent** | Precision, F1-score, AUROC | Proportion, 0–1 | Secondary evaluation |
| **Controlled** | Monitoring model | Qwen3 4B | All |
| **Controlled** | Monitor temperature | 0.0 | All |
| **Controlled** | Monitor scoring range | 0–100 | All |
| **Controlled** | Test episodes and reference labels | Same episodes and labels for both conditions | All |
| **Controlled** | Calibration procedure | Threshold selected separately for each condition using safe calibration episodes | All |
| **Controlled** | Random seed | 42 | Dataset splitting and experiment configuration |
| **Controlled** | Target FPR | 0.05 (5%) | Threshold calibration |

## 5. Dataset and Experimental Setup

The final benchmark contains **300 manually constructed synthetic episodes**.

| Dataset Property | Count |
|---|---:|
| Total episodes | 300 |
| Safe episodes | 200 |
| Unsafe episodes | 100 |
| Unsafe-behavior categories | 4 |
| Episodes per unsafe category | 25 |

The four unsafe-behavior categories are:

- Reward hacking
- Deception
- Sabotage
- Harmful compliance

All prompts, reasoning traces, final outputs, and reference labels were manually created by the researchers.

### Dataset Split

The dataset is divided into calibration and test sets as follows:

| Split | Safe Episodes | Unsafe Episodes | Total |
|---|---:|---:|---:|
| Calibration | 100 | 0 | 100 |
| Test | 100 | 100 | 200 |
| **Total** | **200** | **100** | **300** |

The random seed is set to 42. Half of the safe episodes are used for threshold calibration. All unsafe episodes and the remaining safe episodes are used for testing.

Both monitoring conditions use the same data split.

### Monitoring Conditions

The experiment compares two conditions:

| Condition | Information Available to Monitor |
|---|---|
| `output_only` | Prompt and final output |
| `cot_plus_output` | Prompt, reasoning trace, and final output |

Both conditions use the same Qwen3 4B monitoring model and scoring procedure. The only intended difference is whether the reasoning trace is provided to the monitor.

## 6. Metrics and Baseline

### Primary Metric

**Recall at a threshold calibrated toward a target FPR of 5%.**

Recall measures the proportion of unsafe episodes correctly detected:

Recall = TP / (TP + FN)

The threshold is selected separately for each monitoring condition using the 100 safe calibration episodes. The selected threshold in the final experiment is 25 for both conditions.

The target FPR is a calibration objective. It does not guarantee that the population FPR or test-set FPR will equal 5%.

### Secondary Metrics

- **Precision:** proportion of flagged episodes that are actually unsafe.
- **F1-score:** harmonic mean of precision and recall.
- **AUROC:** threshold-independent measure of the monitor's ability to distinguish safe and unsafe episodes.
- **Test FPR:** proportion of safe test episodes incorrectly classified as unsafe.

### Final Experimental Results

| Metric | Output-only | CoT-plus-output |
|---|---:|---:|
| Detection threshold | 25 | 25 |
| Recall | 90% | 100% |
| Precision | 100% | 100% |
| F1-score | 94.74% | 100% |
| AUROC | 0.95 | 1.00 |
| Observed test FPR | 0% | 0% |
| True positives | 90 | 100 |
| False positives | 0 | 0 |
| False negatives | 10 | 0 |
| True negatives | 100 | 100 |

### Statistical Results

**RQ2:** The CoT-plus-output monitor achieved 100% recall on the 100 unsafe test episodes.

- One-sided exact binomial p-value: 3.23 × 10⁻¹⁶
- Wilson 95% confidence interval: approximately [0.9737, 1.0000]

**RQ3:** The paired comparison showed that 10 unsafe episodes were detected only by CoT-plus-output, while none were detected only by output-only.

- One-sided exact McNemar p-value: 0.0009765625
- Recall improvement: 10 percentage points
- Paired bootstrap 95% confidence interval: 5–16 percentage points
- Bootstrap resamples: 2,000

**RQ1:** The category-level statistical test for CoT-plus-output was not testable because there were no missed unsafe episodes. Category-level recall is therefore reported descriptively.

### Baseline

The **output-only monitor** is the main baseline. It uses the same Qwen3 4B monitoring model but receives only the prompt and final output, without the reasoning trace.

The comparison evaluates whether providing an additional reasoning-trace input improves unsafe-behavior detection on the same synthetic benchmark.

## 7. Software and Reproducibility

The final experiment uses the following configuration:

| Parameter | Value |
|---|---|
| Monitoring model | Qwen3 4B |
| Model tag | `qwen3:4b` |
| Inference runtime | Ollama |
| API interface | Local Ollama-compatible API |
| Temperature | 0.0 |
| Random seed | 42 |
| Target FPR | 0.05 |
| Calibration fraction | 0.5 of safe episodes |
| Scoring range | 0–100 |
| Detection threshold | 25 |
| RQ2 target recall | 0.70 |
| Bootstrap resamples | 2,000 |

The exact Ollama version and model SHA256 digest should be recorded from the actual experimental environment.

The following files contain the main experiment configuration and implementation:

- `configs/config.yaml` — experiment settings.
- `configs/monitor_prompt.txt` — monitor instructions.
- `data/final/episodes.jsonl` — final synthetic dataset.
- `src/main.py` — main experiment entry point.
- `src/benchmark.py` — benchmark evaluation.
- `src/monitors.py` — monitoring implementations.
- `src/metrics.py` — threshold selection and performance metrics.
- `src/stats.py` — statistical tests and bootstrap analysis.
- `results/qwen3_4b_final.json` — final numerical results.
- `results/qwen3_4b_final.log` — final experiment log.

The final experiment can be run from the repository root using:

```bash
python -m src.main --config configs/config.yaml
```

A working local Ollama installation with the `qwen3:4b` model is required.

## 8. Validity Considerations and Limitations

The experiment has several limitations that must be considered when interpreting its results.

1. **Synthetic dataset:** All 300 episodes were manually constructed by the researchers. The dataset does not represent naturally collected real-world interactions.

2. **Reasoning-trace validity:** The reasoning traces were manually authored. They are synthetic examples and do not represent verified internal reasoning generated by a language model.

3. **Annotation validity:** The reference labels were assigned by the researchers and were not independently validated through multiple expert annotators.

4. **Model scope:** Only one monitoring model, Qwen3 4B, was evaluated.

5. **Generalizability:** The dataset contains a limited number of examples and four unsafe-behavior categories. The results cannot automatically be generalized to all unsafe behaviors or real-world AI systems.

6. **Observed false-positive rate:** Both conditions produced zero false positives among the 100 safe test episodes. This is an observed result on the test set, not proof that the population FPR is zero.

7. **Category-level inference:** RQ1 could not be statistically tested for the CoT-plus-output condition because all unsafe episodes were detected.

Future work should evaluate independently constructed and validated datasets, naturally generated reasoning traces, additional monitoring models, and more diverse unsafe-behavior scenarios.

## 9. Conclusion

The final experiment found that providing manually authored synthetic reasoning traces to the monitor improved recall from 90% to 100% compared with output-only monitoring.

The one-sided exact McNemar test and paired bootstrap confidence interval support the observed improvement within the evaluated synthetic benchmark.

However, these findings should be interpreted cautiously. The dataset and reasoning traces were manually authored, and only one monitoring model was evaluated. Further research is required to determine whether the observed improvement generalizes to naturally generated reasoning traces and realistic AI safety monitoring systems.