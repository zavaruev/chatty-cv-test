# Changelog

## 0.0.1 - 2026-12-26

First release of the Chatty CV test solution.

**Submitted**
- `linux/arm64` container image (`solution.tar.gz`, `/solution/run`), all models inside, fully offline.
- Mandatory tasks: `asd` (variants `av` and `v`, causal), `age`, `mood`.
- All five modules: `gestures`, `pose`, `notebook`, `teach`, `lips`.

**Metrics on `test`** (main metric / task points)
| task | value | task points |
|---|---|---|
| asd av | BA 0.814, mAP 0.763 | 0.93 |
| asd v | BA 0.692, mAP 0.609 | 1.11 |
| age | BA 0.703 | 5.95 |
| mood | macro F1 0.659 | 4.08 |
| gestures | macro F1 0.937 | 6.74 |
| pose | AP 0.496 | 3.13 |
| notebook | lines exact 0.014 | 0.00 |
| teach | known acc 0.464 | 3.08 |
| lips | WER 0.814 | 0.00 |

**Checks**
- ASD causality: the official logic (`asd_input` / `compare_causal`) - 100% of decisions match, both variants.
- `tools/check_submission.py` against the x86 equivalent of the image (arm64 execution is impossible
  on the x86 host; the arm64 image is built and smoke-tested in CI):
  age 182.6/167.0 s of the 129.5 s limit (x1.41/x1.29, counted), mood x1.24-x1.61 (counted),
  teach x0.64, notebook/lips within limits; gestures and pose exceed the time limit on the
  measurement host (Xeon X5670, 2010) - they are optional modules.
- Age speed fix: inference at 96x96 with the same weights re-exported with dynamic spatial axes,
  batch 16, and `cv2.setNumThreads(1)` (the OpenCV thread pool otherwise spins inside the checker's
  1-CPU quota). Age went from x3.11 (task not counted) to x1.29-x1.41 (counted) with all
  test thresholds kept (BA 0.703, child 0.863, adult 0.920).
- Mood calibration was re-derived on actor-held-out OOF logits (dev): the achievable frontier
  (max macro F1 0.646 at calm error 0.247; calm 0.11 only at F1 0.60) cannot meet
  calm<=0.10 / race gap<=0.08 on test, so the measured configuration (4.08 points) is kept.
  Full numbers and error analysis: `reports/results_template.md`.
- 77 automated tests, 100% statement coverage of the solution code (`pytest --cov`).
- GitHub Actions CI: unit tests + `linux/arm64` image build under QEMU with smoke tests.

**License**
- AGPL-3.0 with a commercial licensing option; third-party weights and datasets keep their own
  licenses (`reports/TRAINING.md`, `reports/results_template.md`).
