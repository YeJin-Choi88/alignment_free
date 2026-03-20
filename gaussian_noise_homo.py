import os
import glob
import random
import math
from pathlib import Path
import numpy as np
import cv2
import xml.etree.ElementTree as ET


# -------------------------
# 1) Homography Gaussian sampling
# -------------------------
def sample_homography_gaussian(
    H, W,
    p_small=0.7,
    sigma_small=6.0,
    sigma_large=30.0,
    min_disp_small=0.0,
    min_disp_large=8.0,
):
    """
    return:
        H_in2out : origin -> noisy homography (3x3)
        src      : original 4 corners
        dst      : perturbed 4 corners
    """
    src = np.array([
        [0, 0],
        [W - 1, 0],
        [W - 1, H - 1],
        [0, H - 1]
    ], dtype=np.float32)

    if random.random() < p_small:
        sigma = sigma_small
        min_disp = min_disp_small
    else:
        sigma = sigma_large
        min_disp = min_disp_large

    while True:
        noise = np.random.randn(4, 2).astype(np.float32) * sigma
        if np.mean(np.linalg.norm(noise, axis=1)) >= min_disp:
            break

    dst = src + noise

    # 너무 과하게 밖으로 나가면 불안정하니까 적당히 clamp
    dst[:, 0] = np.clip(dst[:, 0], -0.25 * W, 1.25 * W)
    dst[:, 1] = np.clip(dst[:, 1], -0.25 * H, 1.25 * H)

    H_in2out = cv2.getPerspectiveTransform(src, dst)  # origin -> noisy
    return H_in2out.astype(np.float64), src, dst


# -------------------------
# 2) Warp image
# -------------------------
def warp_image_with_H(img, H_in2out, border_mode=cv2.BORDER_CONSTANT):
    """
    img: numpy image (H,W) or (H,W,C)
    H_in2out: origin -> noisy
    """
    Hh, Ww = img.shape[:2]

    warped = cv2.warpPerspective(
        img,
        H_in2out,
        (Ww, Hh),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=0
    )
    return warped


# -------------------------
# 3) Homography point / bbox transform
# -------------------------
def apply_H_to_points(H, pts_xy):
    pts_xy = np.asarray(pts_xy, dtype=np.float64)
    N = pts_xy.shape[0]

    ones = np.ones((N, 1), dtype=np.float64)
    p = np.concatenate([pts_xy, ones], axis=1)   # (N,3)
    q = (H @ p.T).T
    q = q[:, :2] / q[:, 2:3]
    return q


def warp_bbox_xyxy(H, x1, y1, x2, y2):
    corners = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ], dtype=np.float64)

    wc = apply_H_to_points(H, corners)
    xs = wc[:, 0]
    ys = wc[:, 1]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def clip_bbox(x1, y1, x2, y2, W, Hh):
    x1 = max(0.0, min(float(x1), W - 1.0))
    y1 = max(0.0, min(float(y1), Hh - 1.0))
    x2 = max(0.0, min(float(x2), W - 1.0))
    y2 = max(0.0, min(float(y2), Hh - 1.0))

    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def safe_int_min(x):
    return str(int(math.floor(float(x))))


def safe_int_max(x):
    return str(int(math.ceil(float(x))))


# -------------------------
# 4) XML transform
# -------------------------
def transform_one_xml_with_H(
    origin_xml_path: Path,
    out_xml_path: Path,
    H_in2out: np.ndarray,
    min_area_px: float = 10.0,
    keep_empty: bool = True,
    update_filename: bool = True,
):
    tree = ET.parse(str(origin_xml_path))
    root = tree.getroot()

    size = root.find("size")
    if size is None:
        return False

    W = int(size.findtext("width"))
    Hh = int(size.findtext("height"))

    stem = origin_xml_path.stem
    if update_filename:
        fn_node = root.find("filename")
        if fn_node is not None:
            fn_node.text = stem + ".jpg"

    kept = 0
    for obj in list(root.findall("object")):
        bnd = obj.find("bndbox")
        if bnd is None:
            continue

        x1 = float(bnd.findtext("xmin"))
        y1 = float(bnd.findtext("ymin"))
        x2 = float(bnd.findtext("xmax"))
        y2 = float(bnd.findtext("ymax"))

        nx1, ny1, nx2, ny2 = warp_bbox_xyxy(H_in2out, x1, y1, x2, y2)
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
        kept += 1

    if (not keep_empty) and (kept == 0):
        return False

    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_xml_path), encoding="utf-8", xml_declaration=True)
    return True


# -------------------------
# 5) File indexing
# -------------------------
def index_images(root: str):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(root, "**", ext), recursive=True)
    return {Path(p).stem: p for p in files}


def index_xmls(root: str):
    xmls = list(Path(root).rglob("*.xml"))
    return {p.stem: p for p in xmls}


# -------------------------
# 6) Main
# -------------------------
def main():
    # 원본 경로
    ir_root = "/media/yejin/Hello/RGBT_Dataset/LLVIP/visible/test"
    ann_root = "/media/yejin/Hello/RGBT_Dataset/LLVIP/Annotations"

    # 출력 경로
    out_ir_root = "/media/yejin/Hello/RGBT_Dataset/LLVIP/visible_homo_noisy/test"
    out_gt_root = "/media/yejin/Hello/RGBT_Dataset/LLVIP/visible_homo_noisy/test_gt"
    out_ann_root = "/media/yejin/Hello/RGBT_Dataset/LLVIP/Annotations_homo_noisy/visible_test"

    os.makedirs(out_ir_root, exist_ok=True)
    os.makedirs(out_gt_root, exist_ok=True)
    os.makedirs(out_ann_root, exist_ok=True)

    # 재현성
    seed = 42
    random.seed(seed)
    np.random.seed(seed)

    ir_map = index_images(ir_root)
    xml_map = index_xmls(ann_root)

    common = sorted(set(ir_map.keys()) & set(xml_map.keys()))
    print(f"[INFO] IR images: {len(ir_map)}, XML: {len(xml_map)}, matched: {len(common)}", flush=True)

    written_xml = 0
    log_every = 200

    for i, stem in enumerate(common):
        img_path = ir_map[stem]
        xml_path = xml_map[stem]

        # grayscale 그대로 읽기
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[WARN] failed to read image: {img_path}", flush=True)
            continue

        Hh, Ww = img.shape[:2]

        # homography sampling
        H_in2out, src, dst = sample_homography_gaussian(
            Hh, Ww,
            p_small=0.3, #작은 변형이 나올 확률
            sigma_small=12.0, #작은 변형일 때 가우시안 표준 편차
            sigma_large=60.0, #큰 변형일 때 가우시안 표준 편차
            min_disp_small=4.0, #너무 작은 변형을 막기 위한 최소 이동
            min_disp_large=20.0 #큰 변형일 때 최소 이동
        )

        # noisy image 생성
        noisy = warp_image_with_H(img, H_in2out, border_mode=cv2.BORDER_CONSTANT)

        # noisy image 저장
        rel = os.path.relpath(img_path, ir_root)
        out_img_path = os.path.join(out_ir_root, rel)
        os.makedirs(os.path.dirname(out_img_path), exist_ok=True)
        cv2.imwrite(out_img_path, noisy)

        # GT 저장: origin -> noisy H
        gt_path = os.path.join(out_gt_root, stem + ".txt")
        with open(gt_path, "w") as f:
            f.write(" ".join([f"{v:.10f}" for v in H_in2out.flatten()]))

        # XML 변환
        out_xml_path = Path(out_ann_root) / f"{stem}.xml"
        ok = transform_one_xml_with_H(
            origin_xml_path=xml_path,
            out_xml_path=out_xml_path,
            H_in2out=H_in2out,
            min_area_px=10.0,
            keep_empty=True,
            update_filename=True,
        )
        if ok:
            written_xml += 1

        if (i % log_every) == 0:
            mean_disp = np.mean(np.linalg.norm(dst - src, axis=1))
            print(
                f"[{i}/{len(common)}] {stem} "
                f"mean_corner_disp={mean_disp:.2f}px "
                f"xml_written={written_xml}",
                flush=True
            )

    print(f"[DONE] noisy IR : {out_ir_root}", flush=True)
    print(f"[DONE] GT txt   : {out_gt_root}", flush=True)
    print(f"[DONE] noisy XML: {out_ann_root} (written {written_xml})", flush=True)


if __name__ == "__main__":
    main()