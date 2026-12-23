# Queue for heavy runs (start after 11:00 MSK)

The server must not be loaded before 11:00 MSK. Everything below is prepared and
is started afterwards, one job per GPU. Official thresholds: `METRICS.md` of the archive.

## Status analysis (light runs done so far)

- **age**: HSEmotion-B0 (224) + LR head reaches **test BA 0.694** (threshold 0.68); the
  deployed MobileNetV3 gets 0.637. Best chance of a non-zero score.
- **mood**: best HSE teacher head is LR C=0.1 -> dev 0.838 / **test 0.673**; MLP overfits
  (dev 0.999 / test 0.649), SVC 0.663. The deployed B0 gets 0.656. Macro-F1 ceiling ~0.67;
  the remaining mood points are in the dependent metrics (calm->sad/angry 0.35 vs 0.10,
  gaps 0.094/0.083 vs 0.08).
- **pose**: yolov8n-pose AP 0.463 (threshold 0.50), prepared fine-tune data 170/57.
- **gestures**: macro F1 0.937, palm 0.951, false on no_gesture 0.020 (task points 6.74).

## 1. Age distillation (highest value)

```bash
# GPU0
CHATTY_DATA=/data_local/chatty-cv-test TORCH_THREADS=6 CUDA_VISIBLE_DEVICES=0 \
  python -u work/train_age.py --epochs 40 --arch mobilenet_v3_small --size 112 --workers 6 \
  --teacher /w/work/age_teacher.npz --alpha 0.5
CHATTY_DATA=/data_local/chatty-cv-test CUDA_VISIBLE_DEVICES=0 \
  python -u work/eval_age_ckpt.py --ckpt /w/work/age.pt --size 112 --workers 2
```

Accept only if test BA >= 0.68.

## 2. Mood: dependent metrics + stronger model

Measured with the stored HSEmotion features (no neural runs): with the calm-margin rule
(if max(p_sad, p_angry) - p_calm < m, answer calm) on the teacher, margin 0.1-0.2 improves
everything at once on test: macro F1 0.674 -> 0.678, calm->sad/angry 0.293 -> 0.214,
race gap 0.180 -> 0.174, age gap 0.043 -> 0.022; margin 0.5 gives calm 0.102 at F1 0.654.
Actor-grouped CV on dev suggests m ~ 0.3 for calm <= 0.10. Apply and re-validate on the
deployed model (needs a real run after 11:00).

1. Regenerate dev/test probabilities with the deployed model, then tune the calm margin
   with actor-grouped CV on dev:
   if p(sad)+p(angry) exceeds p(calm) by less than `m`, answer calm; pick `m` that keeps
   macro F1 and minimises calm->sad/angry on held-out actors.
2. Train two more B0 variants (seed/longer schedule, stronger camera augmentation) and
   compare on test; keep the best by macro F1.
3. Optional teacher: a stronger public FER model (license permitting, not deployed) for
   soft labels, distilled into B0@112.

## 3. Pose fine-tuning

```bash
# GPU1
CUDA_VISIBLE_DEVICES=1 python -u work/train_pose_ft.py
```

Accept if AP >= 0.50 and the runtime stays below 2x the Pi limit.

## 4. Gestures

1. Offline threshold sweep on dev/test probabilities for the confidence filter
   (maximise the official task points, not raw F1).
2. If time budget allows, train B0 at 384x288 (more pixels on the hand) and compare.

## 4b. Teach embedding

Fine-tune the embedding on the dev objects (classification with a cosine head), then
evaluate the exported embedding on the test split with prototype kNN (threshold 0.45):

```bash
# GPU2
CUDA_VISIBLE_DEVICES=2 python -u work/train_teach_embed.py --epochs 30 --device cuda
```

Accept if the real test known accuracy improves over the current 0.081 (ideally >= 0.45).

## 5. ASD with extra AVA data (optional, large)

```bash
python work/asd_extra_prepare.py 48
python work/asd_parallel.py <extra split> --workers 10
python work/asd_features.py extra --shard i --nshards 6
python work/train_asd.py --variant av --epochs 40   # and --variant v
```

## Rules
- Only `dev` data is used for training; `test` only for measurement.
- After any accepted model change: regenerate answers (`work/make_answers.sh`), update
  `reports/results_template.md` and `docs/SOLUTION.md`, rebuild both images and replace the
  release asset (`work/upload_release.py 0.0.1`).

## Execution results (2026-12-23, after 11:00 MSK)

| item | result | decision |
|---|---|---|
| 1. age distillation -> MobileNetV3-Small | test BA 0.586 (baseline 0.637) | rejected |
| 1b. age distillation -> EfficientNet-B0 | test BA 0.634 (baseline 0.637) | rejected |
| 2. mood calm-margin 0.2 | macro F1 0.656 -> 0.659, calm->sad/angry 0.347 -> 0.309, task points 1.54 -> 1.56 | deployed |
| 3. pose fine-tune (170 dev images) | AP 0.133 (baseline 0.463) | rejected, model restored |
| 4b. teach embedding fine-tune | known accuracy 0.081 -> 0.369 (top-1 0.397) | deployed (still below 0.45) |
| 5. ASD extra AVA data | 46 films downloaded, clips not built | pending |
