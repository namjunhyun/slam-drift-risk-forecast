# SLAM Drift Risk Forecast

**Predicting future local-scale drift in Visual SLAM from runtime telemetry.**
Code, features and results for the paper

> **Visual SLAM 텔레메트리 기반 드리프트 위험도 예측을 위한 머신러닝 모델**
> *Prediction of Drift Risk in Visual SLAM Using Runtime Telemetry*
> Junhyun Nam, Wonse Jo — Incheon National University
> Korean Artificial Intelligence Society conference, 2026 · **Excellent Group Research Award (우수그룹연구상)** · [PDF](paper/AIconf_drift_risk_telemetry.pdf)

<p align="center"><img src="figures/fig2_pipeline.png" width="720"/></p>

## Idea

ORB-SLAM3 already computes a lot of internal state while it runs. We turn **13 runtime telemetry signals + 10 features derived from the estimated pose and bundle-adjustment state** (23-D, no extra sensors, no future frames, no ground truth) into a classifier that answers:

> *Will the local scale error exceed 25% within the next 1 s?*

**Label.** After removing the monocular scale gauge, a window at time *t* is positive when the local scale error
Y′ = |dv − median_run(dv)| exceeds τ = log(1.25) ≈ 0.223 anywhere in [t + h, t + h + 0.5 s], with h = 1.0 s.
The threshold is absolute (physical), so the positive rate varies by run (1.9% to 91.2% across all 69 runs) instead of being forced to a fixed quota.

<p align="center"><img src="figures/fig3_label.png" width="560"/></p>
<p align="center"><sub>Label definition (schematic, not measured data)</sub></p>

## Results — EuRoC Machine Hall (5 sequences · 15 runs · 39,765 windows)

Sequence-level cross-validation; metric is the **per-run ROC-AUC median** with a 95% bootstrap CI.

| Model | Per-run AUC median | 95% CI |
|---|---|---|
| Persistence baseline (uses current ground-truth drift — not deployable) | 0.882 | [0.861, 0.911] |
| Logistic regression | 0.901 | [0.769, 0.957] |
| Random forest | 0.911 | [0.877, 0.947] |
| Histogram gradient boosting | 0.932 | [0.840, 0.946] |
| **Random forest + run-relative normalization** | **0.947** | **[0.919, 0.962]** |
| Gradient boosting + run-relative normalization + IMU features (45-D) | 0.961 | — |

**Limits stated in the paper.** Across all three domains (69 runs), the per-run median drops to 0.629 (logistic) / 0.701 (RF), so transfer across datasets needs more work. With 5 sequences, the smallest attainable sign-permutation p is 0.0625.

### Where every number comes from

Each value in the table is read directly from `results/abs_threshold_20260811/`:

| Table row | Report | Key (`by_group/<arm>/E-MH/per_run/…`) |
|---|---|---|
| Persistence | `full_h1p0/report.json` | `B/persistence` → `run_median`, `run_median_ci95` |
| Logistic regression | `full_h1p0/report.json` | `N/linear_R` |
| Random forest | `full_h1p0/report.json` | `N/rf_R` |
| Gradient boosting | `full_h1p0/report.json` | `N/hgb_R` |
| RF + run-relative | `full_h1p0/report.json` | `N/rf_RZE` |
| + IMU | `imu_h1p0/report.json` | `M/hgb_RZED45` |

## Reproduce

```bash
pip install -r requirements.txt   # scikit-learn 1.8.0: other versions change the random-forest rows
export FK_ROOT=$PWD
python code/abs_threshold_challenge.py 1.0 full   # -> results/abs_threshold_20260811/full_h1p0/
python code/abs_threshold_challenge.py 1.0 imu    # -> results/abs_threshold_20260811/imu_h1p0/
```

Verified: rerunning `full` with scikit-learn 1.8.0 reproduces every row of the table (median and CI) exactly; with 1.6.1 the two random-forest rows shift by < 0.007.

The feature caches in `results/runrel_cache_20260811/` (`cache_full_h1p0.npz`, `cache_imu_h1p0.npz`) are included, so the table reproduces without running SLAM. The script refuses to overwrite an existing output folder — move or delete it first.

Rebuilding the caches from scratch (`code/runrel_cache_build.py`) needs the raw ORB-SLAM3 telemetry runs and the EuRoC / TUM-VI datasets (`EUROC_ROOT`, `TUMVI_ROOT`), which are not part of this repository.

## Layout

```
code/      label, features, models, evaluation (abs_threshold_challenge.py is the entry point)
results/   feature caches + the reports behind every number above
paper/     the 2-page paper (Korean)
figures/   figures from the paper
```

<p align="center"><img src="figures/fig1_trial.png" width="640"/></p>
<p align="center"><sub>EuRoC MH_04: ORB features (left) and an estimated trajectory aligned to ground truth (right)</sub></p>
