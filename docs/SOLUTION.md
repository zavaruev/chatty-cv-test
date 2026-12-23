# Solution documentation

This document describes what the submitted container does, how it is organised, and how each
task is solved. For reproducing the training see [DEVELOPMENT.md](DEVELOPMENT.md), for building
and releasing the image see [BUILD.md](BUILD.md).

## 1. What the product is

The image contains one program, `/solution/run`, which the evaluation harness calls once per task:

```
/solution/run <task> /in <answers file> [--variant av|v]
```

- `/in` is a read-only directory: exactly the contents of `data/<task>/test/input/` of the assignment
  archive (images or clips plus `meta.json`, `faces.csv`, `images.json` where applicable).
- The answers file is written to the path given as the third argument.
- Tasks that are not implemented must exit with code **3** and write nothing. All eight tasks are
  implemented in this submission.
- The container runs offline, with a read-only root filesystem, 1-2 GB of RAM and 1-2 CPU cores.
  Only `/tmp` (2 GB tmpfs) and the output directory are writable.

### Answer formats

| task | answer file | columns / structure |
|---|---|---|
| asd | `asd_av.csv`, `asd_v.csv` | `clip_id,t_s,face_id,score,speaking` - one row per row of `faces.csv` |
| age | `age.csv` | `id,age_group` (`child`/`teen`/`adult`) |
| mood | `mood.csv` | `id,mood` (`calm`/`happy`/`sad`/`angry`) |
| gestures | `gestures.csv` | `id,gesture` (10 classes) |
| teach | `teach.csv` | `id,label` (`itemNN` or `unknown`) |
| pose | `pose.json` | COCO keypoints: `[{"image_id", "category_id": 1, "keypoints": [x,y,v]*17, "score"}]` |
| notebook | `notebook.csv` | `sheet,line,text,correct` |
| lips | `lips.csv` | `id,text` |

IDs are file names without the extension. For `asd`, `t_s` is compared as a number and
`face_id`/`clip_id` must match `faces.csv` exactly.

## 2. Package layout

```
solution/
  run                     dispatcher: parses <task> /in <out> [--variant], imports tasks/<task>.py
  chattylib/
    common.py             image listing/reading, meta.json, atomic CSV writing
    nn.py                 ONNX Runtime session cache, softmax, letterbox helpers, model paths
    asd_proc.py           causal ASD feature extraction (mouth/face crops + log-mel)
    notebook_proc.py      ink mask, deskew, line segmentation, arithmetic normalisation/parsing
  tasks/
    asd.py age.py mood.py gestures.py notebook.py pose.py teach.py lips.py
```

Each task module exposes `main(inp, out, variant)` and returns a process exit code. The dispatcher
returns 3 when the task has no module (or the module fails to import), 2 on bad usage.

## 3. Shared building blocks

### `chattylib.nn`
Thin wrapper around ONNX Runtime (CPU only, `CPUExecutionProvider`). Sessions are cached per model
and thread count. `intra_op_num_threads` is set per call (1 thread on single-core tasks, 2 on
2-core tasks) and `inter_op_num_threads=1`, which keeps the runtime predictable inside the
container limits and makes the output deterministic.

### `chattylib.asd_proc`
Extracts, for every row of `faces.csv` (a face at time `t`), features that only use the past:

- **mouth**: five 48x48 grayscale crops of the lower face at 0.08 s spacing, the last one at `t`;
- **face**: one 64x64 grayscale crop of the whole face at `t`;
- **mel**: 40 log-mel bins x 60 frames (0.6 s) of audio ending at `t`.

Video frames are decoded sequentially with OpenCV and kept in a short history buffer, so a row at
time `t` can never see a frame after `t`. Because of this construction the ASD answer is causal,
which is checked by the harness by re-running the container on clips spliced with other footage.

### `chattylib.notebook_proc`
Classical computer vision for the notebook sheets: adaptive threshold for the ink mask (the pale
grid and the red margin are removed by connected-component filtering), a deskew search that
maximises the sharpness of the horizontal projection, line clustering by vertical component centres,
and normalisation/parsing of arithmetic (`x`/`×`/`·` -> `*`, `÷`/`/` -> `:`, integer division, safe
evaluation without `eval` on untrusted input beyond a digit/operator whitelist).

## 4. Tasks

Every model is a small ONNX file in `solution/chattylib/models/`; all of them run on CPU in the time
limits of the assignment (see `SUBMISSION.md` of the archive).

### 4.1 asd - who is speaking (audio+video and video-only)

- **Model:** `asd_av.onnx` / `asd_v.onnx` (~0.8 MB). Small CNNs encode the mouth stack, the face crop and
  the mel spectrogram; a unidirectional GRU runs over each face track and scores every row. The `v`
  model has no audio branch.
- **Approach:** train on the dev split (48 min of AVA-ActiveSpeaker, 13 878 face rows) with BCE,
  positive weighting and per-track validation. The answer is thresholded at 0.5.
- **Results:** av - BA 0.783, mAP 0.711, AUC 0.862, small faces 0.715 (threshold passed), task points 0.93;
  v - BA 0.684, mAP 0.569 (threshold passed), AUC 0.760, task points 1.01.
- **Limitations:** after the first run, 46 extra AVA-ActiveSpeaker train films (4-minute segments, 460 clips,
  65 463 rows) were added, excluding the task's test films. The thresholds still assume models trained on the
  full AVA, and the Pi 5 real-time limit rules out the heavy pretrained ASD models.

### 4.2 age

- **Model:** `age.onnx` - EfficientNet-B0 (ImageNet weights) fine-tuned on dev, input 112x112.
- **Approach:** 5400 dev faces, weighted sampling for the teen/child minority classes, augmentation
  that re-applies the robot camera degradations (`build/robot_camera.py`) with wider parameter ranges
  than the public profile, so the model does not overfit the visible camera settings.
- **Results:** BA 0.637 (child 0.761 / teen 0.241 / adult 0.910), worst race gap 0.030.
- **Limitations:** teen (10-19) is inherently ambiguous at this resolution; the FairFace age label is
  itself a human estimate.

### 4.3 mood

- **Model:** `mood.onnx` - EfficientNet-B0 fine-tuned on dev, input 112x112.
- **Approach:** CREMA-D faces, weighted sampling (sad is the rarest class), camera augmentation.
- **Results:** macro F1 0.667 (task points 3.43), age-group gap 0.064 passes, race gap 0.121.
- **Limitations:** dev and test actors do not overlap; `sad` is hard; the calm -> sad/angry rate (0.35)
  is above the 0.10 threshold.

### 4.4 gestures

- **Model:** `gestures.onnx` - EfficientNet-B0 at 320x240.
- **Approach:** train on the 900 dev frames (10 classes); a confidence filter (max softmax < 0.8 =>
  `no_gesture`) trades a little macro F1 for far fewer false gestures on empty frames.
- **Results:** macro F1 0.937, palm-stop F1 0.951, false gestures on `no_gesture` 0.020.
- **Note:** the class order is fixed in the module (`CLASSES`); `meta.json` lists the classes in a
  different order and must not be used to map predictions (this is covered by a regression test).

### 4.5 pose

- **Model:** `pose.onnx` - YOLOv8n-pose (COCO keypoints), 640x640 letterboxed input, NMS.
- **Results:** AP 0.463, AP50 0.737.
- **Limitations:** the 640x640 model is at the edge of the Pi 5 time limit; a larger model would score
  better but certainly exceed it.

### 4.6 teach

- **Model:** `teach_embed.onnx` - EfficientNet-B0 feature extractor (160x160, 1280-d).
- **Approach:** prototypes = mean of the 5 training shots per object, cosine similarity, `unknown`
  below 0.5.
- **Results:** known accuracy 0.369 (fine-tuned embedding), unknown accepted 0.827.
- **Limitations:** ImageNet features transfer poorly across the CORe50 recording sessions; stronger
  self-supervised embeddings (DINOv2/CLIP) do not fit the Pi 5 time limit.

### 4.7 notebook

- **Model:** `nb_crnn.onnx` - CNN + BiLSTM + CTC over line crops (15 characters: digits, `+ - * : =`).
- **Approach:** train on synthetic lines rendered with the same handwriting fonts as the sheets,
  fine-tune on the 285 labelled dev lines, decode greedily, merge fragmented bands, then parse and
  check each expression.
- **Results:** lines read exactly 0.014, wrong-answer F1 0.430.
- **Limitations:** the synthetic-to-real gap (scale, kerning, pen) still causes character errors;
  line over-segmentation shifts line numbers on some sheets.

### 4.8 lips

- **Model:** `lips.onnx` - per-frame CNN over 64x64 mouth crops, Bi-GRU, six attention heads
  (one per grammatical slot), vocabularies in `lips_vocab.json`.
- **Approach:** train on 600 dev clips (510 training), 72 sampled frames per clip.
- **Results:** WER 0.814.
- **Limitations:** 510 clips are far too few to learn letter-level lip reading across speakers.

## 5. Model inventory

| file | size | input | output |
|---|---|---|---|
| asd_av.onnx | 0.5 MB | mouth 5x48x48, face 64x64, mel 40x60 | speaking score |
| asd_v.onnx | 0.3 MB | mouth 5x48x48, face 64x64 | speaking score |
| age.onnx (+ .data) | 21 MB | 112x112 RGB | 3 logits |
| mood.onnx | 15 MB | 112x112 RGB | 4 logits |
| gestures.onnx | 15 MB | 320x240 RGB | 10 logits |
| pose.onnx | 13 MB | 640x640 RGB | (1,56,8400) |
| teach_embed.onnx | 15 MB | 160x160 RGB | 1280-d embedding |
| nb_crnn.onnx | 9.5 MB | 1x48xW gray | (T,16) logits |
| lips.onnx | 2.3 MB | 72x1x64x64 gray | 6 slot logits |

All models are exported with ONNX opset 17 and run with ONNX Runtime 1.32.

## 6. Determinism and resource use

- No randomness at inference: fixed preprocessing, greedy decoding, single-threaded reductions.
- Models are 0.3-21 MB; the image is ~513 MB uncompressed (218 MB as `solution.tar.gz`).
- On a development x86 host, ASD processes 72 s of video in ~12 s; the other tasks are far below
  their real-time budgets. Actual Pi 5 timings were not measured (no device available).
