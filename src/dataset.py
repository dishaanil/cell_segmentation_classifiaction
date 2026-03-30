import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from data_utils import parse_xml_instances


class CellInstancePatchDataset(Dataset):
    def __init__(self, train_dir, patch_size=512, augment=True):
        self.train_dir = Path(train_dir)
        self.patch_size = patch_size
        self.augment = augment
        self.slide_stems = [p.stem for p in self.train_dir.glob("*.xml")]

    def __len__(self):
        return len(self.slide_stems) * 4

    def __getitem__(self, idx):
        slide_stem = random.choice(self.slide_stems)
        tif_path = self.train_dir / f"{slide_stem}.tif"
        xml_path = self.train_dir / f"{slide_stem}.xml"

        img_bgr = cv2.imread(str(tif_path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H, W = img_rgb.shape[:2]

        boxes_full, labels_full, masks_full = parse_xml_instances(xml_path, (H, W))

        ps = self.patch_size
        y0 = 0 if H <= ps else random.randint(0, H - ps)
        x0 = 0 if W <= ps else random.randint(0, W - ps)
        y1, x1 = min(y0 + ps, H), min(x0 + ps, W)

        img_crop = img_rgb[y0:y1, x0:x1].copy()
        h0, w0 = img_crop.shape[:2]

        if h0 < ps or w0 < ps:
            pad_img = np.zeros((ps, ps, 3), dtype=np.uint8)
            pad_img[:h0, :w0] = img_crop
            img_crop = pad_img

        Hc, Wc = img_crop.shape[:2]

        new_boxes = []
        new_labels = []
        new_masks = []

        for box, lab, full_mask in zip(boxes_full, labels_full, masks_full):
            x1b, y1b, x2b, y2b = box

            if x2b < x0 or x1b > x1 or y2b < y0 or y1b > y1:
                continue

            sub = full_mask[y0:y1, x0:x1]
            sub_h, sub_w = sub.shape[:2]

            mask_local = np.zeros((ps, ps), dtype=np.uint8)
            mask_local[:sub_h, :sub_w] = sub

            if mask_local.sum() == 0:
                continue

            ys, xs = np.where(mask_local > 0)
            y_min, y_max = ys.min(), ys.max()
            x_min, x_max = xs.min(), xs.max()

            if x_max <= x_min or y_max <= y_min:
                continue

            new_boxes.append([x_min, y_min, x_max, y_max])
            new_labels.append(int(lab))
            new_masks.append(mask_local.astype(np.uint8))

        if len(new_boxes) == 0:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            masks_t = torch.zeros((0, Hc, Wc), dtype=torch.uint8)
        else:
            boxes_t = torch.tensor(new_boxes, dtype=torch.float32)
            labels_t = torch.tensor(new_labels, dtype=torch.int64)
            masks_t = torch.stack([torch.from_numpy(m) for m in new_masks], dim=0)

        if self.augment:
            if random.random() < 0.5:
                img_crop = np.ascontiguousarray(img_crop[:, ::-1])
                if masks_t.shape[0] > 0:
                    masks_t = torch.flip(masks_t, dims=[2])
                    x1_old = boxes_t[:, 0].clone()
                    x2_old = boxes_t[:, 2].clone()
                    boxes_t[:, 0] = Wc - x2_old
                    boxes_t[:, 2] = Wc - x1_old

            if random.random() < 0.5:
                img_crop = np.ascontiguousarray(img_crop[::-1, :])
                if masks_t.shape[0] > 0:
                    masks_t = torch.flip(masks_t, dims=[1])
                    y1_old = boxes_t[:, 1].clone()
                    y2_old = boxes_t[:, 3].clone()
                    boxes_t[:, 1] = Hc - y2_old
                    boxes_t[:, 3] = Hc - y1_old

        img_t = torch.from_numpy(img_crop).permute(2, 0, 1).float() / 255.0

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "masks": masks_t,
            "image_id": torch.tensor([idx]),
        }

        return img_t, target


def collate_fn(batch):
    imgs, tgts = list(zip(*batch))
    return list(imgs), list(tgts)