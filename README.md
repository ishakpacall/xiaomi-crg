# Xiaomi-CRG: group-aware gated residual adaptation of a frozen tabular foundation model

Code for the article

> A. Mardani, M. Ünverdi, H. Turkmen, M. Burukanli, F. Sermet and I. Pacal.
> *Group-Aware Gated Residual Adaptation of a Frozen Tabular Foundation Model for Concrete Compressive Strength Prediction.*

Xiaomi-CRG predicts the 28-day compressive strength of concrete containing supplementary cementitious materials
(fly ash, silica fume and GGBFS) from eight constituent dosages. A frozen, in-context Xiaomi-TabLDM regressor and an
empirical strength prior form the base prediction. An external adapter corrects it:

| Block | Role |
|---|---|
| B1 Composition encoder | 28 deterministic descriptors (17 dosage and ratio inputs, log terms, SCM fractions, SCM × w/b interactions, presence flags) |
| B2 Residual memory | Group-balanced retrieval of cross-fitted residuals from the 8 and 32 nearest training composition groups |
| B3 Correction head | Histogram gradient boosting fitted to donor-only, cross-fitted residuals |
| B4 Gate | Clipping at three residual SDs, distance-dependent damping and a shrinkage weight estimated on a private 20% group split |

No weight of the foundation model is changed. All residuals used to build retrieval features are produced by models
that never saw the query group (donor-only cross-fitting), and every fitted adapter is checked by an automated
leakage audit.

## Repository structure

```
benchmark.py                 conventional regressors and tabular neural networks (Table 8)
scm_2026_nomamba.py          SCM reference configurations: foundation models with empirical priors (Table 7)
run_scm_2026_nomamba.py      one-command runner for the reference configurations
scm_2026_*.py, scm_*.py      priors, foundation-model wrappers, checkpoint download and verification
xiaomi_research/
  xcrg/blocks.py             B1-B4
  xcrg/models.py             frozen-core store, adapter bundle, variant definitions
  xcrg/experiments.py        nested evaluation of Xiaomi-CRG and its ablations, robustness, regimes, conformal intervals, profiling
  xcrg/revision.py           grouping designs, correlated batching errors, physical-consistency sweeps, attribution, cost
  run_experiments.py         entry point for xcrg/experiments.py
  run_revision.py            entry point for xcrg/revision.py
  METHOD.md                  formal definition of the method
addons/                      shared run discovery and audit helpers used by xiaomi_research
analysis/                    scripts that turn the saved predictions into the tables of the paper
figures/                     scripts for Figures 1-6
data/                        data format, template and synthetic data generator (the real data are not included)
vendor/, scm_swift_vendor/   pinned upstream model code (see THIRD_PARTY_NOTICES.md)
licenses/                    upstream licenses and model cards
CHECKPOINTS.json             pinned checkpoint revisions and SHA-256 hashes
```

## Installation

Tested with Python 3.12.10, PyTorch 2.11 (CUDA 12.8), Windows 11 and an NVIDIA GeForce RTX 4090 (24 GB); Linux works
with the same commands. A CUDA GPU is recommended; `--device cpu` is supported but slow.

```bash
python -m venv .venv
# activate the environment, then install PyTorch for your CUDA version from https://pytorch.org
python -m pip install -r requirements.txt
python prepare_scm_2026.py        # downloads and verifies the pinned checkpoints into model_cache/
```

The Xiaomi-TabLDM checkpoint is taken from `occams/Xiaomi-TabLDM` at revision
`b8364615b202cd823833395ec12c644d85895089` (`checkpoints/reg_default.ckpt`).

## Data

The dataset analysed in the paper (1,006 records compiled from 65 published studies) is not distributed with this
repository; it is available from the corresponding author on reasonable request. The code expects
`data/scm_concrete.xlsx` in the layout described in [data/README.md](data/README.md). To run the pipeline without the
real data, generate a synthetic file in the same layout:

```bash
python data/make_synthetic_data.py
```

Results obtained with the synthetic file are only a functional check and cannot be compared with the paper.

## Reproducing the paper

All commands are run from the repository root. Every stage writes to `outputs/`, records a protocol fingerprint
(data, code, split and settings hashes) and resumes from saved predictions if it is interrupted. Add `--smoke` to the
first three steps for a quick check with one seed and one configuration.

1. **Conventional and neural benchmarks** (Table 8, Figure 4)

   ```bash
   python benchmark.py train   --features augmented --out outputs/main     --device cuda
   python benchmark.py test    --features augmented --out outputs/main     --device cuda
   python benchmark.py train   --features raw       --out outputs/main_raw --device cuda
   python benchmark.py test    --features raw       --out outputs/main_raw --device cuda
   ```

2. **SCM reference configurations** with group conformal calibration (Table 7)

   ```bash
   python run_scm_2026_nomamba.py --device cuda --with-uncertainty
   ```

3. **Xiaomi-CRG and its ablations**: nested evaluation, regime holdouts, dosage noise, conformal intervals and
   inference profiling (Tables 7, 9, 11, 12, 14 and 15)

   ```bash
   python xiaomi_research/run_experiments.py all --device cuda --base-out outputs/scm_2026_nomamba
   ```

4. **Grouping designs and further analyses** (Tables 4, 12 and 13; Section 4.5; Section 4.7)

   ```bash
   python xiaomi_research/run_revision.py lock --designs composition,rowblock,neardup_rounding,neardup_batching
   python xiaomi_research/run_revision.py cv   --designs composition,rowblock,neardup_rounding,neardup_batching
   python xiaomi_research/run_revision.py noise
   python xiaomi_research/run_revision.py physics
   python xiaomi_research/run_revision.py attribution
   python xiaomi_research/run_revision.py cost
   ```

   The `lock` stage fixes the outer folds of every grouping design, with a SHA-256 checksum, before any model is
   fitted on them.

5. **Conventional models on the locked folds** (Table 13) and the scikit-learn MLP on the original folds (Table 8)

   ```bash
   for d in composition rowblock neardup_rounding neardup_batching; do
     python analysis/classical_locked_folds.py --design $d --out outputs/classical/$d
   done
   python analysis/classical_locked_folds.py --design dev --features raw      --models MLP --out outputs/classical/dev_raw
   python analysis/classical_locked_folds.py --design dev --features augmented --models MLP --out outputs/classical/dev_augmented
   ```

6. **Tables** (written to `outputs/tables/`)

   | Script | Content |
   |---|---|
   | `analysis/descriptive_statistics.py` | Table 2 and repeated-composition statistics |
   | `analysis/paired_contrasts_xiaomi_variants.py` | fold-level RMSE and Holm-adjusted paired group-bootstrap contrasts (Table 10) |
   | `analysis/leakage_audit.py` | leakage audit of every fitted adapter and gate coefficients (Table 11) |
   | `analysis/regime_summary.py` | regime holdouts and dosage noise (Table 12) |
   | `analysis/grouping_design_contrasts.py` | grouping designs on all records (Table 13) |
   | `analysis/conformal_coverage.py` | group conformal coverage with confidence intervals (Table 14) |
   | `analysis/contrasts_vs_benchmarks.py` | Xiaomi-CRG against the conventional benchmarks |
   | `analysis/revision_summary.py` | summary of the step 4 results |

7. **Figures**: run the scripts in `figures/` from that folder (`python fig3.py`, and so on).

Unit tests: `python test_scm_2026.py`, `python xiaomi_research/test_research.py` and `python addons/test_addons.py`.

### Protocol summary

- Development and holdout partitions: GroupShuffleSplit by exact composition (seed 42, 20% holdout); 809 development
  and 197 holdout records.
- Nested GroupKFold with 5 outer and 3 inner folds; fitting seeds 42, 17, 71, 101 and 202.
- Paired group bootstrap with 2,000 resamples (seed 98765) and Holm adjustment.
- Group conformal calibration on a separate group split (seed 314159, 20% calibration groups).

Computing time on the hardware above: refitting one final Xiaomi-CRG model and predicting 197 records takes about
40 s (Section 4.7 of the paper). The complete pipeline is considerably longer, and steps 3 and 4 account for most of
the time.

## License

The code in this repository is released under the MIT License ([LICENSE](LICENSE)). The vendored upstream code keeps
its own license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model checkpoints are downloaded from their
original sources and are subject to their own terms.

## Citation

If you use this code, please cite the article above; citation metadata are given in [CITATION.cff](CITATION.cff).

## Contact

Prof. Dr. Ali Mardani, Bursa Uludag University (alimardani@uludag.edu.tr)
