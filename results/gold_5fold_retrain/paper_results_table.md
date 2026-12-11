# CASEKG 5-Fold StratifiedGroupKFold Benchmark on 349 Clinician-Adjudicated Gold Cases

- **Validation Protocol:** 5-Fold `StratifiedGroupKFold` strictly grouped by `lineage_group_id` ($N = 349$ Clinician-Adjudicated Gold cases, $348$ independent publication/patient clusters, $0\%$ cross-fold leakage).
- **Confidence Intervals & Hypothesis Testing:** 95% CI via Stratified Non-parametric Bootstrap ($1,000$ resamples); $p$-values via Two-Sided OOF Paired Stratified Bootstrap Difference Test ($1,000$ resamples vs. `Tier_1_Text_Only`).

## Table 1: Main 4-Tier Ablation & Clinical Safety Benchmark (`Mean [95% CI]`)

| Model Tier | Overall Macro-F1 [95% CI] | Rare-3 Macro-F1 [95% CI] | Balanced Acc [95% CI] | Multi-class MCC [95% CI] | Macro-AP [95% CI] | Top-1 ECE $\downarrow$ | CW-ECE $\downarrow$ | Brier $\downarrow$ | Red-Flag Critical Sens ($N=210$) | Red-Flag FN $\downarrow$ | Exact Critical Sens (FN) | $p$-value (vs Tier 1) | CPU Latency |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tier 1: Frozen Biomedical Text Only** | 0.4080 [0.3748, 0.4497] | 0.0370 [0.0000, 0.1000] | 0.4210 [0.3942, 0.4521] | 0.6287 [0.5715, 0.6832] | 0.6557 [0.5977, 0.7479] | 0.0912 | 0.0402 | 0.4006 | 0.9286 | 15 | 0.8143 (39) | Baseline | 2.46 ms |
| **Tier 2: CASEKG (`ObservationEvidenceDiagnosis`)** | 0.5012 [0.4303, 0.5675] | 0.2459 [0.1150, 0.3667] | 0.4883 [0.4281, 0.5512] | 0.6078 [0.5493, 0.6663] | 0.6029 [0.5608, 0.6915] | 0.0938 | 0.0440 | 0.3935 | 0.9000 | 21 | 0.7952 (43) | **0.0270** | 28.43 ms |
| **Tier 3a: CASEKG + Ontology Aug (Unweighted)** | 0.5265 [0.4430, 0.6050] | 0.2971 [0.1436, 0.4395] | 0.5039 [0.4375, 0.5733] | 0.6087 [0.5486, 0.6685] | 0.6170 [0.5657, 0.6984] | 0.0846 | 0.0443 | 0.4003 | 0.9000 | 21 | 0.7857 (45) | **0.0070** | 34.40 ms |
| **Tier 3b: CASEKG + Ontology Aug (`class_weight=balanced`)** | 0.5435 [0.4631, 0.6168] | 0.3293 [0.1757, 0.4658] | 0.5336 [0.4586, 0.6086] | 0.6088 [0.5479, 0.6696] | 0.6168 [0.5676, 0.7072] | 0.1656 | 0.0662 | 0.4278 | 0.8857 | 24 | 0.7762 (47) | **0.0010** | 30.64 ms |
| **Tier 4: CASEKG + Aug (3b) + Inner-CV Calib & Pareto Safety** | 0.5366 [0.4534, 0.6117] | 0.3293 [0.1757, 0.4658] | 0.5268 [0.4497, 0.6037] | 0.5948 [0.5333, 0.6557] | 0.6207 [0.5720, 0.7148] | 0.0249 | 0.0371 | 0.3884 | 0.9333 | 14 | 0.8095 (40) | **0.0010** | 30.69 ms |

## Table 2: Per-Family F1-Score Breakdown Across All 6 Etiology Families

| Model Tier | `MECHANICAL` ($n=102$) | `NEOPLASTIC` ($n=125$) | `INFECTIOUS` ($n=85$) | `INFLAMMATORY` ($n=17$) | `METABOLIC` ($n=10$) | `REFERRED_PAIN` ($n=10$) | Non-Critical Specificity | Top-2 Acc | Clinically Acceptable Acc |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tier 1: Frozen Biomedical Text Only** | 0.7926 | 0.7715 | 0.7727 | 0.1111 | 0.0000 | 0.0000 | 0.9706 | 0.8596 | 0.7736 |
| **Tier 2: CASEKG (`ObservationEvidenceDiagnosis`)** | 0.7440 | 0.7698 | 0.7558 | 0.3846 | 0.3529 | 0.0000 | 0.9650 | 0.8911 | 0.7450 |
| **Tier 3a: CASEKG + Ontology Aug (Unweighted)** | 0.7393 | 0.7722 | 0.7558 | 0.3846 | 0.3529 | 0.1538 | 0.9612 | 0.8825 | 0.7507 |
| **Tier 3b: CASEKG + Ontology Aug (`class_weight=balanced`)** | 0.7299 | 0.7760 | 0.7674 | 0.3846 | 0.3810 | 0.2222 | 0.9550 | 0.8997 | 0.7450 |
| **Tier 4: CASEKG + Aug (3b) + Inner-CV Calib & Pareto Safety** | 0.7213 | 0.7566 | 0.7541 | 0.3846 | 0.3810 | 0.2222 | 0.9722 | 0.8997 | 0.7192 |
