from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm
import torch

from config import CLASS_NAMES, DEVICE, TEST_DIR
from inference import infer_full_slide_maskrcnn
from metrics import rle_encode_instance_mask
from model import get_maskrcnn


def process_test_slide(model_mrcnn, tif_path, score_thresh=0.5, tile=512, stride=384, device=DEVICE):
    img_bgr = cv2.imread(str(tif_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    class_maps = infer_full_slide_maskrcnn(
        model_mrcnn,
        img_rgb,
        tile=tile,
        stride=stride,
        score_thresh=score_thresh,
        device=device,
    )

    row = {"image_id": Path(tif_path).stem}
    for cname in CLASS_NAMES:
        row[cname] = rle_encode_instance_mask(class_maps[cname])
        if row[cname] is None or str(row[cname]).strip() == "":
            row[cname] = "0"

    return row


def generate_submission(weights_path="maskrcnn_detector.pth", output_csv="submission.csv"):
    model_mrcnn = get_maskrcnn(num_classes=5).to(DEVICE)
    model_mrcnn.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model_mrcnn.eval()

    test_tifs = sorted(Path(TEST_DIR).glob("*.tif"))
    print("Found test images:", len(test_tifs))

    submission_rows = []
    for tif_path in tqdm(test_tifs):
        row = process_test_slide(model_mrcnn, tif_path, score_thresh=0.5, tile=512, stride=384, device=DEVICE)
        submission_rows.append(row)

    submission_df = pd.DataFrame(submission_rows, columns=["image_id"] + CLASS_NAMES)

    for col in CLASS_NAMES:
        submission_df[col] = submission_df[col].astype(str)
        submission_df[col] = submission_df[col].replace({"": "0", "nan": "0", "NaN": "0"})

    submission_df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"Saved {output_csv}")


if __name__ == "__main__":
    generate_submission()