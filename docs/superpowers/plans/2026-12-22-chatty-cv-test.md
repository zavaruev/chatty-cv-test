# Chatty CV test assignment - implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Deliver a complete, scored submission for the Chatty CV test: an arm64 Docker image whose `/solution/run` solves the mandatory tasks (ASD av+v, age, mood) and at least two modules (gestures, teach, notebook), plus test answer files, `results_template.md` and `TRAINING.md`.

**Architecture:** One Python package `solution/` copied into the image at `/solution`. A dispatcher parses `<task> /in <out> [--variant]`, each task module loads bundled ONNX models via onnxruntime (CPU) and writes the exact answer format. Models are trained offline here with PyTorch on the public `dev` splits only, exported to ONNX, and bundled. The same image is tested locally as linux/amd64 (this host cannot run arm64) and shipped as linux/arm64 built with docker import (no arm64 emulation available).

**Tech Stack:** Python 3.11, onnxruntime, numpy, opencv-python-headless, PyTorch (training only), ffmpeg (data prep), Docker.

**Spec:** `data/chatty-cv-test-v1/chatty-cv-test/README.md` (+ METRICS.md, SUBMISSION.md, DATA.md)

## Global Constraints

- Offline at runtime; read-only root; writes only to /tmp and /out; no network calls in the image.
- Limits per call: asd/age/mood/gestures/teach 1 core 1 GB; pose/notebook/lips 2 cores 2 GB; +20 s startup grace.
- asd must be causal (no future frames/audio), deterministic.
- Unimplemented task => exit code 3, no output file.
- Image <= 3 GB compressed (solution.tar.gz), linux/arm64, all models inside.
- Never train on `test` items/people/speakers; declare all datasets and weights in TRAINING.md.
- Answer files: one row per label object, exact key formats; CSV UTF-8 with header.

## Current environment facts

- Host: x86_64, 24 cores, ~47 GB RAM, no GPU, no arm64 binfmt (arm64 images cannot run here).
- Docker daemon reachable via `/var/run/docker.sock` with CLI at `/home/node/dockercli/docker`; x86_64 containers run.
- Dev container `chatty-dev` (python:3.11-slim + ffmpeg/git + ML packages) with the workspace mounted at `/w`.
- Submission archive: `data/chatty-cv-test-v1/chatty-cv-test`.
- AVA clips are rebuilt by `tools/prepare_asd.py` (needs internet + ffmpeg); running in background.

## File structure

| path | responsibility |
|---|---|
| `solution/run` | dispatcher: parse args, route to task, exit 3 for unsupported |
| `solution/chattylib/common.py` | IO helpers, meta loading, CSV writing, image loading |
| `solution/chattylib/models/` | bundled ONNX models (small, quantized if needed) |
| `solution/tasks/asd.py` | face/audio feature extraction + AV/V models, causal |
| `solution/tasks/age.py` | face age classifier |
| `solution/tasks/mood.py` | face mood classifier |
| `solution/tasks/gestures.py` | hand gesture classifier |
| `solution/tasks/teach.py` | embedding + kNN + unknown rejection |
| `solution/tasks/notebook.py` | sheet OCR (stretch) |
| `work/train_age.py`, `work/train_mood.py`, `work/train_asd.py`, ... | training/export scripts |
| `work/evaluate.sh` | runs metrics.py per task on test answers |
| `docker/` | image assembly scripts (x86 test image, arm64 final image) |
| `submission/` | final answers, reports, TRAINING.md, solution.tar.gz |

## Task 1: Dev environment and ASD clips

**Files:** container `chatty-dev`, `work/logs/`
- [x] Docker CLI via socket; python:3.11-slim dev container with workspace mount.
- [x] ffmpeg, git, numpy, opencv, pillow, pandas; torch/torchvision/onnx/onnxruntime/sklearn/timm installing.
- [ ] `python tools/prepare_asd.py data/asd/dev` and `.../test` complete; verify clip lists match meta.json (the script checks faces.csv equality).

## Task 2: Runtime skeleton and format self-check

**Files:** Create `solution/run`, `solution/chattylib/common.py`.
**Interfaces:** `run` accepts `task /in /out [--variant av|v]`; `common.read_meta(inp)`, `common.write_csv(path, header, rows)`.
- [ ] Write dispatcher with exit 3 for unimplemented tasks.
- [ ] Test in dev container: `python /w/solution/run age /w/data/.../age/test/input /tmp/age.csv` using a random classifier, then `python tools/metrics.py age data/age/test/labels.csv /tmp/age.csv` returns exit 0 (format OK).
- [ ] Same format check for each task with example answers from `examples/answers/`.

## Task 3: Age classifier (weight 15)

**Files:** Create `work/train_age.py`, `solution/tasks/age.py`, `solution/chattylib/models/age.onnx`.
- [ ] Build loader over `data/age/dev/input/img` + labels.csv; augmentation = robot_camera.face_shot-style re-degradation (use `build/robot_camera.py` functions with randomized params beyond candidate ranges) + flip/brightness.
- [ ] Train MobileNetV3-Small (ImageNet pretrained) at 112 px, class-weighted CE, on dev only; validate with `metrics.py` on test.
- [ ] Iterate: class weights for teen recall, race-gap check; target age balanced accuracy >= 0.85.
- [ ] Export ONNX (opset 17), dynamic batch, verify numeric parity; measure per-face latency; quantize if >10 ms/face on x86 proxy.
- [ ] Wire `age.py`; produce `age.csv` for test; record metrics.

## Task 4: Mood classifier (weight 15)

**Files:** Create `work/train_mood.py`, `solution/tasks/mood.py`, `solution/chattylib/models/mood.onnx`.
- [ ] Baseline HSEmotion ONNX on test, measure macro F1 with metrics.py.
- [ ] Fine-tune a small pretrained FER backbone on dev (actor-disjoint from test), with camera augmentation; handle class imbalance (sad 197).
- [ ] Iterate until macro F1 >= target 0.8 (or best effort), check calm->sad/angry rate and gaps.
- [ ] Export ONNX, wire task, produce test answers.

## Task 5: ASD audio+video and video-only (weight 30)

**Files:** Create `work/extract_asd_features.py`, `work/train_asd.py`, `solution/tasks/asd.py`, models `asd_av.onnx`, `asd_v.onnx`.
- [ ] Feature extraction: per faces.csv row, face crop (aligned by box), mouth ROI sequence at clip fps, audio MFCC/spectrogram at 16 kHz; store per (clip, face, t).
- [ ] Train AV model: audio branch (MFCC conv/GRU) + visual branch (mouth crop CNN), causal temporal model (uni-GRU/TCN), on dev clips; evaluate BA/mAP on test via metrics.py.
- [ ] Train V model: visual-only (mouth motion), causal; evaluate with --video-only.
- [ ] Causality by construction (no future context); verify determinism.
- [ ] Optimize for Pi5 real time: decode with cv2, batch face crops, small models; export ONNX.
- [ ] Wire `asd.py` with `--variant`; produce `asd_av.csv`, `asd_v.csv`; record metrics.

## Task 6: Gestures module

**Files:** Create `work/train_gestures.py`, `solution/tasks/gestures.py`, `solution/chattylib/models/gestures*.onnx`.
- [ ] Baseline: MediaPipe Hands landmarks (21x3) on dev images + MLP; fallback direct CNN on 640x480.
- [ ] Train on dev only, evaluate macro F1 (without no_gesture), palm F1, false-on-no_gesture on test.
- [ ] Target macro F1 >= 0.9; export/wire; produce test answers.

## Task 7: Teach module

**Files:** Create `work/train_teach.py`, `solution/tasks/teach.py`, embedding ONNX.
- [ ] Choose embedding (MobileNetV3 ImageNet / CLIP / DINOv2-small ONNX); kNN per object from 5 shots; unknown by distance threshold calibrated on dev.
- [ ] Evaluate known accuracy and unknown accepted on test; tune threshold.
- [ ] Wire task; produce test answers.

## Task 8 (stretch): Notebook module

- [ ] Sheet rectification (grid detection, perspective), line segmentation, character recognition trained on dev + synthetic handwriting fonts, arithmetic parsing and correctness.
- [ ] Evaluate lines read exactly and wrong-answer F1 on test.

## Task 9: Image assembly and submission

**Files:** Create `docker/build_x86.sh`, `docker/build_arm64.sh`, `work/download_arm64_wheels.sh`, `submission/`.
- [ ] Collect arm64 wheels (onnxruntime, opencv-python-headless, numpy, pillow) into the arm64 rootfs.
- [ ] Build x86 test image with identical content; run `tools/check_submission.py` against it (all tasks, `--repeat 1`).
- [ ] Build arm64 image (docker create/export/import path), `docker save | gzip` <= 3 GB.
- [ ] Fill `results_template.md` with real metrics, write `TRAINING.md`, copy test answers to `submission/`.
- [ ] Final sanity: metrics.py on every answer file; report summary to the user.

## Review Focus

- ASD causality: features may never look past t (+0.2 s); check by running the same clip cut at a random moment.
- Time limits on a Pi 5 are much tighter than this host: prefer tiny models, cv2 decoding, ONNX.
- Answer-key format mismatches (id without extension, t_s as number, face_id with clip prefix) fail whole tasks.
- Hidden camera profile differs: augment across wider distortion/blur/noise ranges.
- Every model weight and dataset must be listed in TRAINING.md or the candidate is disqualified.
