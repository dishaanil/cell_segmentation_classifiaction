import cv2
import numpy as np
import torch

from config import DEVICE, ID_TO_CLASS


def infer_full_slide_maskrcnn(model_mrcnn, img_rgb, tile=512, stride=384, score_thresh=0.5, device=DEVICE):
    H, W = img_rgb.shape[:2]

    class_maps = {
        "Epithelial": np.zeros((H, W), dtype=np.uint16),
        "Lymphocyte": np.zeros((H, W), dtype=np.uint16),
        "Neutrophil": np.zeros((H, W), dtype=np.uint16),
        "Macrophage": np.zeros((H, W), dtype=np.uint16),
    }
    next_id = {k: 1 for k in class_maps.keys()}

    model_mrcnn.eval()
    with torch.no_grad():
        for y0 in range(0, H, stride):
            for x0 in range(0, W, stride):
                y1 = min(y0 + tile, H)
                x1 = min(x0 + tile, W)
                patch = img_rgb[y0:y1, x0:x1]
                ph, pw = patch.shape[:2]

                pad_img = np.zeros((tile, tile, 3), dtype=np.uint8)
                pad_img[:ph, :pw] = patch

                inp = torch.from_numpy(pad_img).permute(2, 0, 1).float() / 255.0
                inp = inp.unsqueeze(0).to(device)

                out = model_mrcnn(inp)[0]

                boxes = out["boxes"].cpu().numpy()
                labels = out["labels"].cpu().numpy()
                scores = out["scores"].cpu().numpy()
                masks = out["masks"].cpu().numpy()

                for box, lab, sc, m in zip(boxes, labels, scores, masks):
                    if sc < score_thresh:
                        continue

                    m_bin = (m[0] > 0.5).astype(np.uint8)
                    m_bin = m_bin[:ph, :pw]
                    if m_bin.sum() == 0:
                        continue

                    cname = ID_TO_CLASS.get(int(lab), None)
                    if cname is None:
                        continue

                    inst_id = next_id[cname]
                    ys, xs = np.where(m_bin > 0)

                    class_maps[cname][ys + y0, xs + x0] = inst_id
                    next_id[cname] += 1

    return class_maps


def load_rgb_tif(tif_path):
    img_bgr = cv2.imread(str(tif_path))
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)