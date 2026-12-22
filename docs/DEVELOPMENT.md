# Development

How to train, evaluate and test the solution. For the image build see [BUILD.md](BUILD.md).

## 1. Environment

Two disposable Docker containers are used on the development machine (nothing is installed on
the host):

- `chatty-dev` - `python:3.11-slim` with `ffmpeg`, `git`, numpy, OpenCV, PyTorch (CPU),
  ONNX Runtime, scikit-learn, timm. Used for data preparation, evaluation and tests.
- `chatty-gpu` - CUDA container with PyTorch (CUDA) and the same Python packages. Used for training.

Both mount this repository at `/w`; the GPU container also has a fast copy of the task data at
`/data_local/chatty-cv-test`. The training scripts read the data root from `CHATTY_DATA`
(default `/w/data/chatty-cv-test-v1/chatty-cv-test`).

## 2. Data preparation

The ASD videos are not redistributed: `tools/prepare_asd.py` downloads the AVA segments and rebuilds
the clips.

```bash
python tools/prepare_asd.py data/asd/dev        # official, single-threaded (~3 h for both splits)
python work/asd_parallel.py data/asd/dev --workers 12 --reuse <build dir>   # same output, ~10 min
```

`work/asd_parallel.py` writes the same `input/clips`, `input/faces.csv`, `faces.csv` and
`input/meta.json`; the result was verified byte-identical to the shipped `faces.csv`.
Other tasks are already provided as images in the archive.

## 3. Training

All training runs on the GPU container, one job per GPU, for example:

```bash
# face classifiers (age, mood, gestures)
python work/train_age.py      --epochs 25 --arch mobilenet_v3_small --size 112 --workers 6
python work/train_mood.py     --epochs 30 --arch mobilenet_v3_small --size 112 --workers 6
python work/train_gestures.py --epochs 30 --arch efficientnet_b0 --width 320 --height 240

# compact student CNN (optional)
python work/train_student.py --task mood --size 112 --epochs 25 --teacher /w/work/mood_teacher.npz --alpha 0.5

# active speaker detection
python work/asd_features.py dev          # causal features, ~25 s per clip (use --shard i --nshards n)
python work/train_asd.py --variant av --epochs 30
python work/train_asd.py --variant v  --epochs 30

# notebook CRNN + fine-tuning on the real dev lines
python work/train_nb_crnn.py --steps 4000 --device cuda
python work/finetune_nb.py --steps 1000

# lips
python work/lips_extract.py dev
python work/train_lips.py --epochs 60 --batch 8
```

Each training script saves the best checkpoint by validation score and exports an ONNX model to
`/w/work/<task>.onnx`. Copy it into `solution/chattylib/models/` to use it in the solution.

## 4. Evaluation

`work/make_answers.sh` runs the solution on a test split and prints the official metrics:

```bash
sh work/make_answers.sh age
sh work/make_answers.sh gestures
sh work/make_answers.sh asd
# or a single task from any directory
python solution/run mood /data_local/chatty-cv-test/data/mood/test/input /tmp/mood.csv
python tools/metrics.py mood data/mood/test/labels.csv /tmp/mood.csv
```

`python tools/check_submission.py <image>` runs the full harness (Docker, format checks, timing,
causality) exactly like the evaluators; on an x86 host it needs an x86 equivalent of the image
(`Dockerfile.amd64`).

## 5. Tests

```bash
pip install -r requirements-dev.txt
pytest -q tests
pytest -q tests --cov=solution --cov-report=term-missing
```

The suite (55 tests, 96% statement coverage of `solution/`) covers:

- the shared helpers (`common`, `nn`, `asd_proc`, `notebook_proc`) including edge cases;
- every task module with stubbed ONNX outputs: answer format, row order, class mapping, thresholds,
  NMS, the video-only ASD variant, the notebook merge of fragmented lines;
- the dispatcher contract: exit code 2 without arguments, exit code 3 for unknown tasks, `main`
  present in every task module.

Tests must not depend on the real model weights or on the task data: stub `chattylib.nn.run` or
build a tiny ONNX model on the fly.

## 6. Conventions

- Code, comments and docstrings in English; identifiers snake_case.
- One module per task in `solution/tasks/`, shared logic in `solution/chattylib/`.
- Models and vocabularies live in `solution/chattylib/models/`; the runtime loads them by relative
  path and never touches the network.
- Never train on `test` items, people or speakers.
