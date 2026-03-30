from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import CLASS_NAMES, DEVICE, VAL_TIF_DIR, VAL_TRUTH_CSV
from inference import infer_full_slide_maskrcnn


def rle_encode_instance_mask(mask: np.ndarray) -> str:
    pixels = mask.flatten(order="F").astype(np.int32)
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1

    rle = []
    for i in range(0, len(runs) - 1):
        start = runs[i]
        end = runs[i + 1] if i + 1 < len(runs) else len(pixels) - 1
        length = end - start
        val = pixels[start]
        if val > 0:
            rle.extend([val, start, length])

    if not rle:
        return "0"
    return " ".join(map(str, rle))


def rle_decode_instance_mask(rle: str, shape_hw):
    H, W = shape_hw
    if not rle or str(rle).strip() in ("", "0", "nan"):
        return np.zeros((H, W), dtype=np.uint16)

    parts = list(map(int, rle.split()))
    flat = np.zeros(H * W, dtype=np.uint16)

    for i in range(0, len(parts), 3):
        val, start, leng = parts[i], parts[i + 1], parts[i + 2]
        flat[start - 1:start - 1 + leng] = val

    return flat.reshape((H, W), order="F")


def adapted_rand_f1(gt_mask, pred_mask):
    gt_ids = [i for i in np.unique(gt_mask) if i != 0]
    pr_ids = [i for i in np.unique(pred_mask) if i != 0]

    if len(gt_ids) == 0 and len(pr_ids) == 0:
        return 1.0
    if len(gt_ids) == 0 or len(pr_ids) == 0:
        return 0.0

    TP = 0
    used_pred = set()
    for gid in gt_ids:
        gbin = (gt_mask == gid)
        for pid in pr_ids:
            if pid in used_pred:
                continue
            pbin = (pred_mask == pid)
            inter = np.logical_and(gbin, pbin).sum()
            if inter > 0:
                TP += 1
                used_pred.add(pid)
                break

    FP = len(pr_ids) - len(used_pred)
    FN = len(gt_ids) - TP

    prec = TP / (TP + FP + 1e-9)
    rec = TP / (TP + FN + 1e-9)
    if prec + rec == 0:
        return 0.0
    return float(2 * prec * rec / (prec + rec))


def build_row_for_slide(model_mrcnn, tif_path, score_thresh=0.5):
    img_bgr = cv2.imread(str(tif_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    class_maps = infer_full_slide_maskrcnn(
        model_mrcnn,
        img_rgb,
        tile=512,
        stride=384,
        score_thresh=score_thresh,
        device=DEVICE,
    )

    row = {"image_id": Path(tif_path).stem}
    for cname in CLASS_NAMES:
        row[cname] = rle_encode_instance_mask(class_maps[cname])
    return row


def score_on_val(model_mrcnn, score_thresh=0.5):
    truth_df = pd.read_csv(VAL_TRUTH_CSV)
    per_class_scores = {c: [] for c in CLASS_NAMES}

    for _, row in tqdm(truth_df.iterrows(), total=len(truth_df)):
        slide_id = row["image_id"]
        tif_path = VAL_TIF_DIR / f"{slide_id}.tif"

        pred_row = build_row_for_slide(model_mrcnn, tif_path, score_thresh=score_thresh)

        img_bgr = cv2.imread(str(tif_path))
        H, W = img_bgr.shape[:2]

        for cname in CLASS_NAMES:
            gt_rle = row[cname]
            pr_rle = pred_row[cname]
            gt_mask = rle_decode_instance_mask(gt_rle if isinstance(gt_rle, str) else "", (H, W))
            pr_mask = rle_decode_instance_mask(pr_rle, (H, W))
            f1_c = adapted_rand_f1(gt_mask, pr_mask)
            per_class_scores[cname].append(f1_c)

    scores = {c: float(np.mean(v)) if len(v) > 0 else 0.0 for c, v in per_class_scores.items()}
    mean_f1 = np.mean(list(scores.values()))
    return scores, float(mean_f1)