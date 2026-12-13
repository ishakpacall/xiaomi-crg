# Third-party code and model weights

The folders `vendor/` and `scm_swift_vendor/` contain upstream source code copied at pinned commits so that the
experiments can be rerun exactly. Each component keeps its original license; the license texts and model cards are in
`licenses/`. Commits and file hashes are listed in `UPSTREAM_SOURCES.json`; checkpoint revisions and hashes are listed
in `CHECKPOINTS.json`. No model weights are included in this repository; `prepare_scm_2026.py` downloads them from
their original locations.

| Component | Folder | Upstream | License |
|---|---|---|---|
| Xiaomi-TabLDM | `vendor/tabldm` | https://github.com/xiaomi-research/xiaomi-tabldm | Apache License 2.0 (`licenses/xiaomi_LICENSE.txt`) |
| TabICL / TabICLv2 | `vendor/tabicl` | https://github.com/soda-inria/tabicl | BSD 3-Clause (`licenses/tabicl_LICENSE.txt`) |
| EXAONE Tabular | `vendor/exaonetabular` | https://github.com/LGAI-Research/EXAONE-Tabular | BSD-3-Clause-LG AI Research (`licenses/exaone_LICENSE.txt`) |
| GBDT-guided piecewise linear embeddings | `vendor/gbdt_guided_piecewise_linear_embeddings*.py` | https://github.com/LGAI-Research/gbdt-guided-piecewise-linear-embeddings | BSD-3-Clause-LG AI Research (`licenses/ple_LICENSE.txt`) |
| Mitra (AutoGluon) | `vendor/scm_mitra_vendor` | https://github.com/autogluon/autogluon | Apache License 2.0 (`licenses/mitra_LICENSE.txt`, `licenses/autogluon_LICENSE.txt`) |
| TabSwift | `scm_swift_vendor` | LAMDA-Tabular | MIT (`licenses/tabswift_LICENSE.txt`) |

Model weights are subject to their own terms, for example the EXAONE AI Model License Agreement
(`licenses/exaone_weights_LICENSE.txt`, non-commercial) and the TabSwift weight notice
(`licenses/tabswift_weights_LICENSE.txt`, `licenses/tabswift_weights_NOTICE.md`).

## Local modifications

Three small changes were made to the vendored code for device handling and numerical robustness. Each is marked in
the source with a comment that starts with `SCM_`:

- `vendor/tabldm/_sklearn/base.py`: a bare `cuda` device is resolved to the current GPU index (`SCM_XIAOMI_CUDA_INDEX_FIX_V1`).
- `vendor/exaonetabular/model/attention.py`: a math-kernel fallback for scaled dot-product attention (`SCM_SDPA_MATH_FALLBACK_V1`).
- `vendor/exaonetabular/checkpoint.py`: a float32 round-off tolerance in the quantile check of the regression checkpoint (`SCM_WINDOWS_QUANTILE_FIX_V1`).

The prediction weights of the models are not changed by these modifications.
