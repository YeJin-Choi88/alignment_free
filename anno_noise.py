import os
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
import math


def load_H_from_gt_txt(gt_path: str) -> np.ndarray:
    vals = Path(gt_path).read_text().strip().split()
    if len(vals) < 14:
        raise ValueError(f"GT file malformed: {gt_path}, got {len(vals)} values")
    Hflat = list(map(float, vals[5:14]))
    return np.array(Hflat, dtype=np.float64).reshape(3, 3)


def apply_H_to_points(H: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    N = pts_xy.shape[0]
    ones = np.ones((N, 1), dtype=np.float64)
    p = np.concatenate([pts_xy.astype(np.float64), ones], axis=1)
    q = (H @ p.T).T
    q = q[:, :2] / q[:, 2:3]
    return q


def warp_bbox_xyxy(H: np.ndarray, x1, y1, x2, y2):
    corners = np.array([[x1, y1],
                        [x2, y1],
                        [x2, y2],
                        [x1, y2]], dtype=np.float64)
    wc = apply_H_to_points(H, corners)
    xs = wc[:, 0]; ys = wc[:, 1]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def clip_bbox(x1, y1, x2, y2, W: int, Hh: int):
    x1 = max(0.0, min(x1, W - 1.0))
    y1 = max(0.0, min(y1, Hh - 1.0))
    x2 = max(0.0, min(x2, W - 1.0))
    y2 = max(0.0, min(y2, Hh - 1.0))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def safe_int(x):
    return str(int(round(float(x))))

def safe_int_min(x): return str(int(math.floor(float(x))))
def safe_int_max(x): return str(int(math.ceil (float(x))))

def transform_voc_xml_with_gt(
    ann_root: str,
    gt_root: str,
    out_ann_root: str,
    min_area_px: float = 10.0,
    keep_empty: bool = True,
    update_filename: bool = True,
    H_is_forward: bool = True,
):
    ann_root = Path(ann_root)
    gt_root = Path(gt_root)
    out_ann_root = Path(out_ann_root)
    out_ann_root.mkdir(parents=True, exist_ok=True)

    xml_paths = list(ann_root.rglob("*.xml"))
    print("xml files:", len(xml_paths), flush=True)

    gt_paths = list(gt_root.glob("*.txt"))
    print("gt  files:", len(gt_paths), flush=True)
    if len(gt_paths) == 0:
        print("[ERROR] gt_root has no txt files:", gt_root, flush=True)
        return

    matched = 0
    written = 0
    miss_gt = 0

    for xp in xml_paths:
        stem = xp.stem
        gt_path = gt_root / f"{stem}.txt"
        if not gt_path.exists():
            miss_gt += 1
            if miss_gt <= 10:
                print("[MISS GT]", stem, "expected:", gt_path, flush=True)
            continue

        matched += 1

        tree = ET.parse(str(xp))
        root = tree.getroot()

        size = root.find("size")
        if size is None:
            continue
        W = int(size.findtext("width"))
        Hh = int(size.findtext("height"))

        H = load_H_from_gt_txt(str(gt_path))
        H = np.linalg.inv(H)

        if update_filename:
            fn_node = root.find("filename")
            if fn_node is not None:
                fn_node.text = stem + ".jpg"

        objects = root.findall("object")
        kept_objects = 0

        for obj in list(objects):  # remove 안전하게
            bnd = obj.find("bndbox")
            if bnd is None:
                continue

            x1 = float(bnd.findtext("xmin"))
            y1 = float(bnd.findtext("ymin"))
            x2 = float(bnd.findtext("xmax"))
            y2 = float(bnd.findtext("ymax"))

            nx1, ny1, nx2, ny2 = warp_bbox_xyxy(H, x1, y1, x2, y2)
            clipped = clip_bbox(nx1, ny1, nx2, ny2, W, Hh)

            if clipped is None:
                root.remove(obj)
                continue

            nx1, ny1, nx2, ny2 = clipped
            area = (nx2 - nx1) * (ny2 - ny1)
            if area < min_area_px:
                root.remove(obj)
                continue

            bnd.find("xmin").text = safe_int_min(nx1)
            bnd.find("ymin").text = safe_int_min(ny1)
            bnd.find("xmax").text = safe_int_max(nx2)
            bnd.find("ymax").text = safe_int_max(ny2)
            kept_objects += 1

        if (not keep_empty) and (kept_objects == 0):
            continue

        rel = xp.relative_to(ann_root)
        out_path = out_ann_root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        tree.write(str(out_path), encoding="utf-8", xml_declaration=True)
        written += 1

    print(f"matched={matched}, written={written}, miss_gt={miss_gt}", flush=True)
    print("done:", str(out_ann_root), flush=True)


def main():
    # ✅ train만 처리 (gt_root가 train_gt이기 때문)
    transform_voc_xml_with_gt(
        ann_root="/media/yejin/Hello/RGBT_Dataset/LLVIP/Annotations",
        gt_root="/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared_noisy/test_gt",
        out_ann_root="/media/yejin/Hello/RGBT_Dataset/LLVIP/Annotations_noisy/train",
        min_area_px=10.0,
        keep_empty=True,
        H_is_forward=True,
    )


if __name__ == "__main__":
    main()