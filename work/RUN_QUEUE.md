# Queue for heavy runs (start after 11:00 MSK)

The server must not be loaded before 11:00 MSK. Everything below is prepared and
verified, and is started afterwards, one job per GPU.

## 1. Age distillation (highest value: crosses the 0.68 threshold)

Teacher: HSEmotion-B0 (224 px) features + logistic head, **test BA 0.694** (measured).
Student: MobileNetV3-Small at 112 px (fast enough for the Pi 5 limit).

```bash
# GPU0
CHATTY_DATA=/data_local/chatty-cv-test TORCH_THREADS=6 CUDA_VISIBLE_DEVICES=0 \
  python -u work/train_age.py --epochs 40 --arch mobilenet_v3_small --size 112 --workers 6 \
  --teacher /w/work/age_teacher.npz --alpha 0.5
# then evaluate on test
CHATTY_DATA=/data_local/chatty-cv-test CUDA_VISIBLE_DEVICES=0 \
  python -u work/eval_age_ckpt.py --ckpt /w/work/age.pt --size 112 --workers 2
```

Accept only if the test balanced accuracy is >= 0.68 (then copy `work/age.onnx` to
`solution/chattylib/models/`, regenerate `age.csv`, rebuild and re-release the image).

## 2. Pose fine-tuning (AP 0.463, threshold 0.50)

```bash
# GPU1
CUDA_VISIBLE_DEVICES=1 python -u work/train_pose_ft.py
```

The dataset is prepared (`work/pose_yolo_prepare.py`, 170 train / 57 val images).
After export, evaluate with `CHATTY_GPU=1 python solution/run pose ...` and the official
`tools/metrics.py pose`. Accept if AP >= 0.50 and the runtime stays below 2x the limit.

## 3. ASD with extra AVA data (optional, large)

```bash
python work/asd_extra_prepare.py 48          # download + manifest (~1 h, network)
python work/asd_parallel.py <extra split> --workers 10
python work/asd_features.py extra --shard i --nshards 6
python work/train_asd.py --variant av --epochs 40   # and --variant v
```

## Notes
- Only `dev` data is used for training; `test` only for measurement.
- After any accepted model change: regenerate the answers (`work/make_answers.sh`),
  update `reports/results_template.md` and `docs/SOLUTION.md`, rebuild the images,
  and replace the release asset (`work/upload_release.py 0.0.1`).
