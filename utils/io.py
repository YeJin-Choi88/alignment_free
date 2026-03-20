# utils/io.py
from pathlib import Path
import numpy as np
from PIL import Image

def load_gray01(path: str) -> np.ndarray:
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    a = arr.astype(np.float32)
    maxv = float(a.max()) if a.size else 1.0
    if maxv > 255.0:
        a = a / 65535.0
    else:
        a = a / 255.0
    return a

def read_H9(path: str) -> np.ndarray:
    vals = Path(path).read_text().strip().split()
    if len(vals) != 9:
        raise ValueError(f"GT file must contain 9 floats, got {len(vals)}: {path}")
    H = np.array(list(map(float, vals)), dtype=np.float32).reshape(3, 3)
    return H