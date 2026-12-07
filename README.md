# TriAudit Toolkit

TriAudit Toolkit is a research library for risk screening with structured measurements, narrative disclosures and document layout. It extends the framework introduced in *Multimodal Fraud Detection in Financial Statements: A Trimodal Attention Network With Contrastive Evidence Chain Construction* (IEEE Access, 2026) into a CPU-oriented, configurable implementation. This is a subsequent implementation, not the original experimental code or weights.

The library provides a trainable trimodal network, source-linked evidence chains, chronological evaluation and an independent benchmark. It is intended for research and prioritization of human review, not for making findings of fraud.

## Installation

Python 3.10 or later. A CPU build of PyTorch is sufficient. No external service or model download is required.

```sh
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
```

For a CPU-specific PyTorch wheel, follow the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) before installing this package.

## Quick start

```sh
triaudit generate sample.jsonl --domain finance --size 800 --seed 0
triaudit train sample.jsonl checkpoint --epochs 8
triaudit predict checkpoint sample.jsonl evidence.jsonl --explain
```

The last command illustrates inference on the supplied records, including training records; it is **not** a test-set evaluation. Use the benchmark or an independent holdout for performance assessment. `checkpoint/` contains weights and a JSON feature schema. Load checkpoints only from trusted sources.

### Python API

```python
import torch
from triaudit import Config, TriAudit, temporal_split
from triaudit.synthetic import generate
from triaudit.metrics import evaluate

torch.set_num_threads(1)
records = generate('finance', n=800, seed=0)
train, valid, test = temporal_split(records, 2015, 2017)
model = TriAudit(Config(epochs=8, seed=0)).fit(train, valid)
scores = model.predict_proba(test)
print(evaluate([r['label'] for r in test], scores, model.cutoff))
print(model.explain(test[:1], top=3))
model.save('checkpoint')
```

## Architecture

```text
numeric values + availability -> projected residual MLP ----+
text -> overlapping hashed n-grams -> learned chunk pooling +-> modality self-attention
page anchors -> geometry + layout deviation -> page pooling -+         |
                                                           numerical <- text <- layout (ordered stages)
                                                                       |
                                                        gated residual fusion -> risk score
                                                                       |
                                                 clean-reference distance + evidence chain
```

The numerical stream preserves named features and missingness. Text spans retain character offsets; the layout stream uses named, normalized bounding boxes and clean-training templates. Ordered cross-attention operates on text chunks and page tokens by default. A pooled-vector variant is available for comparison with the paper. Quality estimates downweight uncertain pages; modality dropout permits training for partially missing records. Training combines weighted binary cross-entropy, contrastive alignment and normalized cross-covariance regularization.

The evidence output includes numeric perturbation deltas, ranked text spans, page indices and anchor distances, modality anomaly scores and attention weights. These are diagnostic signals, not causal or legal explanations. See [method notes](docs/method.md) for the equation mapping and implementation choices.

## Data and domains

| Domain | Numeric inputs | Text | Layout |
|---|---|---|---|
| `finance` | Accounting ratios, accruals, valuation indicators | Filing disclosures | Filing tables and footnotes |
| `valuation` | Level 3 exposure, NAV gaps, sensitivity | Valuation memoranda | Supporting valuation tables |
| `aml` | Transaction and counterparty aggregates | Customer and payment narratives | KYC and supporting documents |
| `insurance` | Claim and invoice measures | Adjuster notes | Claim documentation |

Each domain has a reproducible generator with named variables and domain vocabulary. These are simulated tasks, not validated industry data or regulatory models. Custom domains use the same record schema, documented in [data format](docs/data.md). The local adapters also provide selected accounting ratios from two annual statements and optional named-anchor extraction from digital PDFs (`pip install -e '.[pdf]'`). For SEC work, `triaudit edgar-join filings.jsonl enforcement.jsonl joined.jsonl --as-of-year 2020` matches already assembled filing inputs to curated enforcement events by CIK and fiscal year. This is a local adapter; it does not scrape EDGAR or infer labels from release text.

## Benchmark

```sh
triaudit benchmark benchmark/reproduced --size 800 --epochs 8 --seeds 0 1 2
# Short smoke run
triaudit benchmark benchmark/smoke --quick --size 800 --epochs 2 --seeds 0
```

The suite compares eight classical baselines, six neural ablations and the full network. It includes missing modalities, layout corruption, shifted class-conditional signals, weak labels, limited labels and two nominal data sizes. All datasets are synthetic and generated locally. Training uses years through 2015, validation 2016–2017, test 2018–2019. Templates, scaling, model selection and thresholds never use test labels. The benchmark uses validation AP to select epochs and validation F1 to set the threshold. Seeds control the generated cohort as well as training; standard deviations therefore reflect both sources of variation.

The [leaderboard](benchmark/results/leaderboard.csv) ranks within each domain/scenario/size by mean AP. [Per-run metrics](benchmark/results/runs.csv), compressed per-record predictions, split IDs, training histories and the environment manifest are included. The independent evaluator accepts external predictions using exact record IDs:

```sh
triaudit score sample.jsonl validation_scores.jsonl test_scores.jsonl
```

Each prediction line must contain `id` and `score` (a finite number in [0,1]); use the corresponding generated data and the same split boundaries. See [benchmark protocol](benchmark/README.md).

### Measured results (synthetic, three seeds)

| Domain / scenario | Nominal n | ROC AUC | AP | F1 |
|---|---:|---:|---:|---:|
| aml / standard | 800 | 0.950 | 0.764 | 0.656 |
| finance / drift | 800 | 0.763 | 0.379 | 0.298 |
| finance / label_noise | 800 | 0.930 | 0.617 | 0.494 |
| finance / limited_labels | 800 | 0.930 | 0.697 | 0.545 |
| finance / missing | 800 | 0.905 | 0.580 | 0.407 |
| finance / ocr_noise | 800 | 0.941 | 0.693 | 0.404 |
| finance / standard | 800 | 0.936 | 0.729 | 0.592 |
| finance / standard | 1600 | 0.961 | 0.782 | 0.695 |
| insurance / standard | 800 | 0.945 | 0.754 | 0.672 |
| valuation / standard | 800 | 0.951 | 0.740 | 0.697 |

The full network is not uniformly best. In the standard 800-record financial task, concatenation without hierarchical attention has higher mean AP (0.758 versus 0.729); the random forest also has higher mean AP (0.751). Drift reduces full-network AP to 0.379. In OCR noise, the no-quality variant has higher F1 than the full network. These results are retained rather than selecting favorable configurations. See the complete leaderboard for all methods and dispersion.

## Limitations

The default text and layout encoders are lightweight alternatives to FinBERT and LayoutLMv2; no pretrained backbone, OCR engine, page-image embedding or original EDGAR/AAER corpus is bundled. The layout score requires consistently named anchors. Unmatched enforcement labels are weak negatives, and release timing must be audited by users. Weighted BCE scores are not calibrated fraud probabilities. Text attention and perturbation deltas do not establish causality. Synthetic results cannot establish accuracy on real filings, transaction monitoring or claims. No deployment or external adoption is claimed.

## Repository layout

- `src/triaudit/`: feature transforms, network, training, domain adapters and CLI
- `benchmark/`: protocol and measured outputs
- `examples/`: runnable examples and sample records
- `tests/`: automated checks
- `docs/`: method mapping, schema and release validation

## Citation and license

Please cite the research article when using the method:

```bibtex
@article{ping2026triaudit,
  author = {Ping, Wenjie and Jiao, Yanan and Fan, Huijie and Zhang, Xuguang},
  title = {Multimodal Fraud Detection in Financial Statements: A Trimodal Attention Network With Contrastive Evidence Chain Construction},
  journal = {IEEE Access},
  year = {2026},
  volume = {14},
  pages = {80456--80468},
  doi = {10.1109/ACCESS.2026.3695466}
}
```

See [CITATION.cff](CITATION.cff) for bibliographic metadata. The new software is proposed for release under the MIT license, subject to rights-holder approval. The article is CC BY 4.0; third-party dependencies retain their respective licenses. Project correspondence: Wenjie Ping (wp302@georgetown.edu).
