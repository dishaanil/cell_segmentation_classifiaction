import numpy as np
import xml.etree.ElementTree as ET
from skimage import draw

from config import CLASS_TO_ID


def parse_xml_instances(xml_path, image_shape_hw):
    H, W = image_shape_hw
    tree = ET.parse(xml_path)
    root = tree.getroot()

    boxes_full = []
    labels_full = []
    masks_full = []

    for ann in root.findall("Annotation"):
        attr_blk = ann.find("Attributes")
        if attr_blk is None:
            continue
        attr = attr_blk.find("Attribute")
        if attr is None:
            continue
        ctype = attr.get("Name")
        if ctype not in CLASS_TO_ID:
            continue

        regions = ann.find("Regions")
        if regions is None:
            continue

        for region in regions.findall("Region"):
            verts_node = region.find("Vertices")
            if verts_node is None:
                continue

            pts = []
            for v in verts_node.findall("Vertex"):
                x = float(v.get("X"))
                y = float(v.get("Y"))
                pts.append((x, y))

            if len(pts) < 3:
                continue

            pts = np.array(pts)
            rr, cc = draw.polygon(pts[:, 1], pts[:, 0], shape=(H, W))
            inst_mask = np.zeros((H, W), dtype=np.uint8)
            inst_mask[rr, cc] = 1

            ys, xs = np.where(inst_mask == 1)
            if ys.size == 0 or xs.size == 0:
                continue

            x1, x2 = xs.min(), xs.max()
            y1, y2 = ys.min(), ys.max()

            if x2 <= x1 or y2 <= y1:
                continue

            boxes_full.append([x1, y1, x2, y2])
            labels_full.append(CLASS_TO_ID[ctype])
            masks_full.append(inst_mask)

    if len(boxes_full) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, H, W), dtype=np.uint8),
        )

    return (
        np.array(boxes_full, dtype=np.float32),
        np.array(labels_full, dtype=np.int64),
        np.stack(masks_full, axis=0),
    )