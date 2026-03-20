# make_ir_noisy_and_gt_and_noisy_xml.py
# - IR(또는 RGB) 이미지에 R/T/Scale(등방/비등방) affine perturbation 적용해서 noisy 이미지 저장
# - PyTorch affine_grid/grid_sample (align_corners=True) 에 "실제로" 쓰인 A(2x3)로부터
#   픽셀 좌표계 H(origin->noisy)를 정확히 계산해서 GT로 저장
# - VOC XML annotation도 동일한 H(origin->noisy)로 bbox를 noisy 이미지에 맞게 변환해 저장
#
# 중요:
# 1) GT H는 origin->noisy 로 저장한다.
# 2) XML bbox 변환에서는 inv(H) 하지 않는다. (origin annotation -> noisy image)
# 3) align_corners=True 기준의 좌표 변환식을 사용한다.

import os, glob, math, random
from pathlib import Path
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET

import torch
import torch.nn.functional as F


# -------------------------
# 1) Gaussian(혼합) R/T/Scale 샘플링
# -------------------------
def sample_affine_gaussian_rst(
    B, device,
    p_small=0.7,

    rot_small_deg=2.0,
    rot_large_deg=10.0,
    min_rot_small_deg=0.2,
    min_rot_large_deg=5.0,

    trans_small_px=6.0,
    trans_large_px=100.0,
    min_trans_small_px=0.0,
    min_trans_large_px=40.0,

    scale_small_logsig=0.03,
    scale_large_logsig=0.10,
    min_scale_dev_small=0.0,
    min_scale_dev_large=0.05,

    anisotropic=True,
):
    thetas, dus, dvs, sxs, sys = [], [], [], [], []
    for _ in range(B):
        is_small = (random.random() < p_small)

        sr = rot_small_deg if is_small else rot_large_deg
        st = trans_small_px if is_small else trans_large_px
        min_r = min_rot_small_deg if is_small else min_rot_large_deg
        min_t = min_trans_small_px if is_small else min_trans_large_px

        slog = scale_small_logsig if is_small else scale_large_logsig
        min_sdev = min_scale_dev_small if is_small else min_scale_dev_large

        # rotation
        while True:
            rot = torch.randn(1, device=device) * sr
            if rot.abs() >= min_r:
                break
        theta = rot * math.pi / 180.0

        # translation
        while True:
            t = torch.randn(2, device=device) * st
            if torch.norm(t) >= min_t:
                break
        du, dv = t[0], t[1]

        # scale (log-normal)
        def sample_scale():
            return torch.exp(torch.randn(1, device=device) * slog)

        if anisotropic:
            while True:
                sx = sample_scale()
                sy = sample_scale()
                if (abs(float(sx.item() - 1.0)) >= min_sdev) or (abs(float(sy.item() - 1.0)) >= min_sdev):
                    break
        else:
            while True:
                s = sample_scale()
                if abs(float(s.item() - 1.0)) >= min_sdev:
                    break
            sx, sy = s, s

        thetas.append(theta)
        dus.append(du); dvs.append(dv)
        sxs.append(sx); sys.append(sy)

    return (
        torch.cat(thetas).view(B),
        torch.stack(dus).view(B),
        torch.stack(dvs).view(B),
        torch.cat(sxs).view(B),
        torch.cat(sys).view(B),
    )


# -------------------------
# 2) warp + A 반환
# -------------------------
def warp_affine_px_rst(img, theta, du, dv, sx, sy, padding_mode="zeros", return_A=False):
    """
    img: (B,C,H,W)
    theta: (B,) rad
    du,dv: (B,) pixels
    sx,sy: (B,) scale
    """
    B, C, H, W = img.shape
    device, dtype = img.device, img.dtype

    c = torch.cos(theta).to(dtype)
    s = torch.sin(theta).to(dtype)
    sx = sx.to(dtype); sy = sy.to(dtype)

    # pixel -> normalized translation (align_corners=True)
    tx = (du / ((W - 1) / 2.0)).to(dtype)
    ty = (dv / ((H - 1) / 2.0)).to(dtype)

    # A maps out_norm -> in_norm (grid_sample inverse mapping)
    A = torch.zeros(B, 2, 3, device=device, dtype=dtype)
    A[:, 0, 0] = sx * c
    A[:, 0, 1] = -sy * s
    A[:, 1, 0] = sx * s
    A[:, 1, 1] = sy * c
    A[:, 0, 2] = tx
    A[:, 1, 2] = ty

    grid = F.affine_grid(A, img.size(), align_corners=True)
    out = F.grid_sample(img, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True)

    if return_A:
        return out, A
    return out


# -------------------------
# 3) A(2x3) -> 픽셀 좌표계 H
# -------------------------
def H_pix_from_A_align_corners_true(A_2x3: np.ndarray, H: int, W: int) -> np.ndarray:
    """
    A_2x3: affine_grid에 들어간 A (out_norm -> in_norm)
    return: H_out2in (out_pix -> in_pix) in pixel coords
    """
    A3 = np.eye(3, dtype=np.float64)
    A3[:2, :3] = A_2x3.astype(np.float64)

    # pixel -> norm (align_corners=True)
    P2N = np.array([
        [2.0 / (W - 1.0), 0, -1],
        [0, 2.0 / (H - 1.0), -1],
        [0, 0, 1]
    ], dtype=np.float64)

    # norm -> pixel
    N2P = np.array([
        [(W - 1.0) / 2.0, 0, (W - 1.0) / 2.0],
        [0, (H - 1.0) / 2.0, (H - 1.0) / 2.0],
        [0, 0, 1]
    ], dtype=np.float64)

    return N2P @ A3 @ P2N  # out_pix -> in_pix


# -------------------------
# 4) 이미지 IO
# -------------------------
def load_gray(path: str) -> np.ndarray:
    img = Image.open(path)
    arr = np.array(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr

def to_torch_gray(arr: np.ndarray, device) -> torch.Tensor:
    a = arr.astype(np.float32)
    maxv = float(a.max()) if a.size else 1.0
    if maxv > 255.0:
        a = a / 65535.0
    else:
        a = a / 255.0
    return torch.from_numpy(a)[None, None, ...].to(device)  # (1,1,H,W)

def save_gray01(t: torch.Tensor, out_path: str, ref_dtype: np.dtype):
    x = t.squeeze().detach().cpu().numpy()
    x = np.clip(x, 0.0, 1.0)

    if ref_dtype == np.uint16:
        y = (x * 65535.0 + 0.5).astype(np.uint16)
        im = Image.fromarray(y, mode="I;16")
    else:
        y = (x * 255.0 + 0.5).astype(np.uint8)
        im = Image.fromarray(y, mode="L")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    im.save(out_path)


# -------------------------
# 5) XML bbox warp (origin->noisy)
# -------------------------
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

def safe_int_min(x): return str(int(math.floor(float(x))))
def safe_int_max(x): return str(int(math.ceil (float(x))))

def transform_one_xml_with_H(origin_xml_path: Path, out_xml_path: Path, H_in2out: np.ndarray,
                             min_area_px: float = 10.0, keep_empty: bool = True, update_filename: bool = True):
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
# 6) 파일 인덱스
# -------------------------
def index_images(root: str):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(root, "**", e), recursive=True)
    return {Path(p).stem: p for p in files}  # stem -> fullpath

def index_xmls(root: str):
    xmls = list(Path(root).rglob("*.xml"))
    return {p.stem: p for p in xmls}  # stem -> xml path


# -------------------------
# 7) main
# -------------------------
def main():
    # 원본
    ir_root  = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared/test"
    ann_root = "/media/yejin/Hello/RGBT_Dataset/LLVIP/Annotations"  # xml들이 여기 있다고 가정

    # 출력
    out_ir_root  = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared_noisy/test"
    out_gt_root  = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared_noisy/test_gt"
    out_ann_root = "/media/yejin/Hello/RGBT_Dataset/LLVIP/Annotations_noisy/ir_test"

    os.makedirs(out_ir_root, exist_ok=True)
    os.makedirs(out_gt_root, exist_ok=True)
    os.makedirs(out_ann_root, exist_ok=True)

    # 재현성
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ir_map  = index_images(ir_root)
    xml_map = index_xmls(ann_root)

    common = sorted(set(ir_map.keys()) & set(xml_map.keys()))
    print(f"[INFO] IR images: {len(ir_map)}, XML: {len(xml_map)}, matched: {len(common)}", flush=True)

    log_every = 200
    written_xml = 0

    for i, stem in enumerate(common):
        ir_path = ir_map[stem]
        xml_path = xml_map[stem]

        ir_arr = load_gray(ir_path)
        ref_dtype = ir_arr.dtype
        ir_t = to_torch_gray(ir_arr, device=device)  # (1,1,H,W)

        # 샘플링 + 워프 (A도 받기)
        theta, du, dv, sx, sy = sample_affine_gaussian_rst(
            B=1, device=ir_t.device,
            p_small=0.0,                 # 예: 항상 large
            trans_large_px=50.0,
            min_trans_large_px=50.0,
        )
        ir_noisy, A_t = warp_affine_px_rst(ir_t, theta, du, dv, sx, sy, padding_mode="zeros", return_A=True)

        # noisy IR 저장
        rel = os.path.relpath(ir_path, ir_root)
        out_img_path = os.path.join(out_ir_root, rel)
        save_gray01(ir_noisy, out_img_path, ref_dtype=ref_dtype)

        # GT H(origin->noisy) 계산 (A 기반, align_corners=True)
        Hh, Ww = ir_arr.shape[:2]
        A_np = A_t[0].detach().cpu().numpy()     # (2,3) out_norm->in_norm
        H_out2in = H_pix_from_A_align_corners_true(A_np, Hh, Ww)  # out_pix->in_pix
        H_in2out = np.linalg.inv(H_out2in)                         # in_pix->out_pix (origin->noisy)

        # GT 저장: 9개만 저장 (H_in2out)
        gt_path = os.path.join(out_gt_root, stem + ".txt")
        with open(gt_path, "w") as f:
            f.write(" ".join([f"{v:.10f}" for v in H_in2out.flatten()]))

        # XML 변환 저장 (origin annotation -> noisy image)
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
            ang_deg = float(theta[0].detach().cpu()) * 180.0 / math.pi
            du_px = float(du[0].detach().cpu())
            dv_px = float(dv[0].detach().cpu())
            print(f"[{i}/{len(common)}] {stem}  rot={ang_deg:.2f}deg  du={du_px:.1f}px  dv={dv_px:.1f}px  xml_written={written_xml}", flush=True)

    print(f"[DONE] noisy IR: {out_ir_root}", flush=True)
    print(f"[DONE] GT H txt : {out_gt_root}", flush=True)
    print(f"[DONE] noisy XML: {out_ann_root}  (written {written_xml})", flush=True)


if __name__ == "__main__":
    main()