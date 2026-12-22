# Changelog

## 0.0.1 - 2026-12-22

First release of the Chatty CV test solution.

**Submitted**
- `linux/arm64` container image (`solution.tar.gz`, `/solution/run`), all models inside, fully offline.
- Mandatory tasks: `asd` (variants `av` and `v`, causal), `age`, `mood`.
- All five modules: `gestures`, `pose`, `notebook`, `teach`, `lips`.

**Metrics on `test`** (main metric / task points)
| task | value | task points |
|---|---|---|
| asd av | BA 0.670 | 0.00 |
| asd v | BA 0.586 | 0.00 |
| age | BA 0.637 | 0.00 |
| mood | macro F1 0.656 | 1.54 |
| gestures | macro F1 0.937 | 6.74 |
| pose | AP 0.463 | 0.00 |
| notebook | lines exact 0.014 | 0.00 |
| teach | known acc 0.081 | 0.00 |
| lips | WER 0.814 | 0.00 |

**Checks**
- ASD causality: the official logic (`asd_input` / `compare_causal`) - 100% of decisions match, both variants.
- `tools/check_submission.py` against the x86 equivalent of the image (mini age copy): run, answer format, metrics.
- 77 automated tests, 100% statement coverage of the solution code (`pytest --cov`).
- GitHub Actions CI: unit tests + `linux/arm64` image build under QEMU with smoke tests.

**License**
- AGPL-3.0 with a commercial licensing option; third-party weights and datasets keep their own
  licenses (`reports/TRAINING.md`, `reports/results_template.md`).
