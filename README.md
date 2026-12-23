# Chatty CV test - solution

![Chatty CV test](docs/img/banner.svg)

Solution to the Chatty computer-vision test assignment (CrazyBots): a **linux/arm64 container image**
that answers the robot tasks through `/solution/run <task> /in <out> [--variant av|v]`.

**Submission image:** [solution.tar.gz (release 0.0.1)](https://github.com/zavaruev/chatty-cv-test/releases/download/0.0.1/solution.tar.gz) -
load with `docker load -i solution.tar.gz`, tag `chatty-cv-solution:latest`, architecture linux/arm64, ~218 MB.

![Solution architecture](docs/img/architecture.svg)

## Results on `test`

![Main metrics vs thresholds](docs/img/results.svg)

| task | main metric | value | threshold | target | task points |
|---|---|---|---|---|---|
| asd, av | balanced accuracy | 0.670 | 0.82 | 0.90 | 0.00 |
| asd, v | balanced accuracy | 0.586 | 0.72 | 0.82 | 0.00 |
| age | balanced accuracy | 0.637 | 0.68 | 0.85 | 0.00 |
| mood | macro F1 | 0.659 | 0.65 | 0.80 | 1.56 |
| gestures | macro F1 | 0.937 | 0.90 | 0.97 | 6.74 |
| pose | AP | 0.463 | 0.50 | 0.62 | 0.00 |
| notebook | lines read exactly | 0.014 | 0.95 | 0.99 | 0.00 |
| teach | known accuracy | 0.369 | 0.45 | 0.80 | 0.00 |
| lips | WER | 0.814 | 0.35 | 0.15 | 0.00 |

Full `tools/metrics.py` outputs and the error analysis are in `reports/results_template.md`.

## Repository layout

```
solution/               the program copied into the image as /solution
  run                   entry point: <task> /in <out> [--variant av|v], exit code 3 for skipped tasks
  chattylib/            shared code: ONNX inference (nn.py), ASD (asd_proc.py), notebook (notebook_proc.py)
  tasks/                one module per task (asd, age, mood, gestures, notebook, pose, teach, lips)
  chattylib/models/     bundled ONNX models and vocabularies
work/                   training and experiments (GPU), not part of the image
  train_*.py            model training
  asd_parallel.py       parallel rebuild of the AVA clips
  make_answers.sh       run the solution on test and print the official metrics
tests/                  pytest suite (55 tests, 96% coverage of solution/)
reports/                results (results_template.md) and the data/weights list (TRAINING.md)
submission/answers/     answer files for the test split
docs/                   detailed documentation (solution, build, development)
Dockerfile.arm64        submission image (linux/arm64)
Dockerfile.amd64        x86 equivalent used for local checks
Dockerfile.ci           image used by GitHub Actions
.github/workflows/      CI: unit tests + arm64 image build/smoke test
```

## Quick start

```bash
# run one task locally (needs the task input directory)
python solution/run age /path/to/age/test/input /tmp/age.csv

# unit tests
pip install -r requirements-dev.txt && pytest -q tests

# build the submission image and archive it
docker build --platform linux/arm64 -f Dockerfile.arm64 -t chatty-cv-solution:latest .
docker save chatty-cv-solution:latest | gzip > solution.tar.gz
```

Detailed documentation: [docs/SOLUTION.md](docs/SOLUTION.md) (architecture and tasks),
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) (training, evaluation, tests),
[docs/BUILD.md](docs/BUILD.md) (image and release).

## Limitations and honesty

Every dataset and weight is listed in `reports/TRAINING.md`. Training used only the open `dev` splits;
`test` was used for measurement only. The container makes no network calls.
The main limitations are real-time limits on the Pi 5 (small models only) and the small amount of
training data available for ASD, which keep several tasks below their thresholds.

## License

Code and materials in this repository are licensed under [GNU AGPL-3.0](LICENSE.md).
A **commercial license** is available for use that cannot comply with the AGPL - contact the repository owner.
Third-party components (model weights, datasets) keep their own licenses - see
`reports/results_template.md` section 3 and `reports/TRAINING.md`.
