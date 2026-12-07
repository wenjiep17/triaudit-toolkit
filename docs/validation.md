# Release validation

Local environment: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, scikit-learn 1.8.0, pytest 9.0.2, pdfplumber 0.11.9. The bundled benchmark uses one CPU thread, seeds 0/1/2 and eight epochs. No GPU, network calls, credentials, original paper weights or external datasets were used.

| Check | Outcome |
|---|---|
| Editable build/install with installed dependencies (`pip install -e '.[dev,pdf]' --no-deps --no-build-isolation`) | Passed |
| Declared direct dependency version compatibility | Passed in local environment |
| Python bytecode compilation | Passed |
| `pytest -q` | 22 passed, including digital PDF extraction and accounting ratios |
| Same-seed training | Exact prediction equality in the two-epoch unit test |
| Checkpoint roundtrip | Exact prediction equality in unit test |
| Train-only scaling and template immutability on validation/test | Passed |
| Chronological partitions and exact prediction-ID coverage | Passed |
| Full benchmark | 123 evaluations completed |
| Independent recomputation (`python benchmark/verify_results.py`) | 123 runs, 41,280 prediction records verified |
| CLI generate, train, predict, explain, score | Passed |
| Independent CLI rerun, finance/standard/800/seed 0 full | AUC, AP, F1, precision, recall, MCC and threshold exactly match stored run; Brier differs by 5.4e-9 due to float precision |
| API demo and independent baseline example | Passed |
| Citation metadata | YAML parse and article DOI/authors checked; full CFF schema validation not run |

The second whole-suite rerun was not completed within the local execution window; seed reproducibility is established by the unit test and independent full-model CLI rerun, not by repeating all 123 evaluations. The optional PDF adapter was checked on a generated digital document. The EDGAR matching logic was checked on constructed filing/enforcement rows, not a downloaded corpus. The GitHub Actions workflow is supplied but has not run on GitHub. Clean-environment dependency resolution, external vulnerability database auditing, cross-platform performance and production data validation were not performed. Direct dependency versions were checked locally; this is not a security certification.

Before release, confirm the designated publisher's permission, software authorship, project maintenance responsibility, rights-holder name in LICENSE, and any applicable research or institutional disclosure requirements. The project-level software citation is provisional; paper authorship is listed separately and accurately. No original software authorship or third-party deployment is asserted.
