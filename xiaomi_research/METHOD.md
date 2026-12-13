# Method definition and evidence scope

The method is a candidate frozen-Xiaomi extension. In this repository, SCM
in concrete describes supplementary cementitious materials and the empirical
concrete-strength prior. The Xiaomi paper's synthetic SCM pretraining refers
to structural causal models. These meanings must not be conflated.

Let f be the frozen-core prediction with a fit-only linear concrete prior.
Training core predictions are obtained by GroupKFold cross-fitting. The
residual target is e_i = y_i - f_{-group(i)}(x_i). A correction model h is fitted
to honest OOF core predictions, optional composition descriptors and optional
group-balanced residual-retrieval features. The nonlinear expert is histogram
gradient boosting, compared to a same-feature standardized ridge regressor.

With the gate enabled, the final prediction is:

$$\hat y(x) = f(x) + \alpha\,\exp[-\max(d(x)/\tau-1,0)]\,
\operatorname{clip}(h(x),-3s_e,3s_e).$$

Here tau is the 95th percentile of reference groups' nearest-different-group
standardized composition distance, and s_e is the standard deviation of fit-only
OOF residuals, floored at 1 MPa. The scalar alpha is constrained to [0,1] and
learned from a separate group holdout inside the fit partition, using squared
error with a fixed 0.01 variance-normalized penalty. Core/head components are
then refitted on all fit rows; outer validation/test labels remain excluded.

For head-training retrieval features, every query fold is fully removed before
computing donor OOF residuals. This second cross-fitting layer prevents a
query's label influencing its retrieved neighbour errors via a donor's core
context. Final inference memory uses only the fit partition's OOF residuals.

The architecture is inspired by existing retrieval and regression correction
principles. It is not a reproduction of TabR or LoCalPFN, does not learn their
attention mechanisms, and does not fine-tune the Xiaomi Transformer. Innovation
and useful improvement require the matched baseline/component experiments;
they are not established by naming the method or the number of components.

## Primary references checked

- Xiaomi-TabLDM Team (2026), *Xiaomi-TabLDM: A Tabular Foundation Model Technical Report*,
  arXiv:2609.03880. [Paper](https://arxiv.org/abs/2609.03880).
  [Official implementation](https://github.com/xiaomi-research/xiaomi-tabldm).
  The released model uses in-context learning; this package preserves the
  project's existing revision-pinned runtime/checkpoints.
- Gorishniy et al., *TabR*, arXiv:2307.14338 / ICLR 2024.
  [Paper](https://arxiv.org/abs/2307.14338).
  [Official code](https://github.com/yandex-research/tabular-dl-tabr).
  Retrieval of training examples is prior art; our group residual memory is a
  different, explicitly tested adapter mechanism.
- Thomas et al. (2024), *Retrieval & Fine-Tuning for In-Context Tabular Models*,
  NeurIPS 37. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c40daf14d7a6469e65116507c21faeb7-Abstract-Conference.html).
  The original study combines neighbour retrieval with Transformer fine-tuning;
  this implementation uses no Transformer fine-tuning.

No external dataset is supplied. Original holdout results, input-noise studies
and within-dataset regime tests are exploratory internal evidence. A publication
must retain that distinction and avoid validated mix-design, carbon-reduction,
universal improvement, conditional conformal-coverage or guaranteed-Q1 claims.
