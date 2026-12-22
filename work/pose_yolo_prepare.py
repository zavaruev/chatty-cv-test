"""Convert the pose dev split to YOLO-pose format for ultralytics fine-tuning."""
import json
import os
import shutil

import cv2

D = "/data_local/chatty-cv-test/data/pose/dev"
OUT = "/data_local/pose_yolo"
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def main():
    gt = json.load(open(os.path.join(D, "keypoints.json")))
    images = {im["id"]: im for im in gt["images"]}
    anns = [a for a in gt["annotations"] if a.get("category_id", 1) == 1]
    per_img = {}
    for a in anns:
        per_img.setdefault(a["image_id"], []).append(a)
    for sub in ["train", "val"]:
        os.makedirs(os.path.join(OUT, "images", sub), exist_ok=True)
        os.makedirs(os.path.join(OUT, "labels", sub), exist_ok=True)
    n_tr = n_va = 0
    for iid, im in images.items():
        if iid not in per_img:
            continue
        W, H = im["width"], im["height"]
        lines = []
        for a in per_img[iid]:
            if a.get("num_keypoints", 0) == 0 or a.get("iscrowd"):
                continue
            x, y, w, h = a["bbox"]
            if w <= 1 or h <= 1:
                continue
            kp = a["keypoints"]
            vals = []
            for k in range(17):
                px, py, v = kp[3 * k], kp[3 * k + 1], kp[3 * k + 2]
                vals += [px / W, py / H, 2 if v > 0 else 0]
            lines.append("0 %.6f %.6f %.6f %.6f " % ((x + w / 2) / W, (y + h / 2) / H, w / W, h / H) +
                         " ".join("%.6f" % v for v in vals))
        if not lines:
            continue
        sub = "val" if (hash(str(iid)) % 5 == 0) else "train"
        shutil.copyfile(os.path.join(D, "input", "img", im["file_name"]),
                        os.path.join(OUT, "images", sub, im["file_name"]))
        with open(os.path.join(OUT, "labels", sub, im["file_name"].rsplit(".", 1)[0] + ".txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        if sub == "train":
            n_tr += 1
        else:
            n_va += 1
    with open(os.path.join(OUT, "dataset.yaml"), "w") as f:
        f.write(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
        f.write(f"kpt_shape: [17, 3]\nflip_idx: {FLIP}\n")
    print("train images", n_tr, "val images", n_va)


if __name__ == "__main__":
    main()
