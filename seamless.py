import os

import numpy as np
from PIL import Image

INPUT_DIR = "img"
OUTPUT_SEAMLESS = os.path.join("output", "seamless")
OUTPUT_TILED = os.path.join("output", "tiled")
OUTPUT_COMPARE = os.path.join("output", "compare")

TILE_GRID = 3


def _best_offset(arr: np.ndarray, axis: int, n_candidates: int = 40) -> int:
    """Возвращает сдвиг с минимальным градиентом на линии разреза."""
    size = arr.shape[axis]
    lo, hi = size // 5, 4 * size // 5
    candidates = np.linspace(lo, hi, n_candidates, dtype=int)

    best_off, best_score = size // 2, float("inf")
    for off in candidates:
        a = arr[:, off - 1] if axis == 1 else arr[off - 1, :]
        b = arr[:, off] if axis == 1 else arr[off, :]
        score = float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
        if score < best_score:
            best_score, best_off = score, int(off)
    return best_off


def _roll_to_center(arr: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Сдвигает изображение так, чтобы шов оказался в гладкой зоне."""
    src = arr.astype(np.float32)
    dx = _best_offset(src, axis=1)
    dy = _best_offset(src, axis=0)
    rolled = np.roll(np.roll(src, dx, axis=1), dy, axis=0)
    return rolled, dx % arr.shape[1], dy % arr.shape[0]


def make_seamless_blend(arr: np.ndarray, blend_fraction: float = 0.30) -> np.ndarray:
    """Сдвиг + косинусное смешение. Быстро, артефакт усреднения в зоне шва."""
    src = arr.astype(np.float32)
    H, W = src.shape[:2]
    rolled, seam_x, seam_y = _roll_to_center(src)

    bw = max(1, int(W * blend_fraction))
    bh = max(1, int(H * blend_fraction))

    raw_dx = np.abs(np.arange(W, dtype=np.float32) - seam_x)
    raw_dy = np.abs(np.arange(H, dtype=np.float32) - seam_y)
    dist_x = np.minimum(raw_dx, W - raw_dx)
    dist_y = np.minimum(raw_dy, H - raw_dy)

    wx = np.where(dist_x < bw / 2, np.cos(np.pi * dist_x / bw) ** 2, 0.0)
    wy = np.where(dist_y < bh / 2, np.cos(np.pi * dist_y / bh) ** 2, 0.0)

    mx = wx[np.newaxis, :, np.newaxis]
    my = wy[:, np.newaxis, np.newaxis]
    mask = mx + my - mx * my

    result = src * mask + rolled * (1.0 - mask)
    return np.clip(result, 0, 255).astype(np.uint8)


def make_seamless_periodic(arr: np.ndarray) -> np.ndarray:
    """Moisan 2011: декомпозиция I = u + v в частотной области. Сравнительный метод."""
    src = arr.astype(np.float64)
    H, W = src.shape[:2]

    q_h = 2.0 * np.cos(2.0 * np.pi * np.arange(H) / H)
    q_w = 2.0 * np.cos(2.0 * np.pi * np.arange(W) / W)
    eig = q_h[:, np.newaxis] + q_w[np.newaxis, :] - 4.0
    eig[0, 0] = 1.0

    periodic = np.empty_like(src)
    for c in range(src.shape[2]):
        ch = src[:, :, c]
        b = np.zeros((H, W))
        b[0, :] += ch[0, :] - ch[-1, :]
        b[-1, :] += ch[-1, :] - ch[0, :]
        b[:, 0] += ch[:, 0] - ch[:, -1]
        b[:, -1] += ch[:, -1] - ch[:, 0]
        V = np.fft.fft2(b) / eig
        V[0, 0] = 0.0
        u = ch - np.real(np.fft.ifft2(V))
        u += ch.mean() - u.mean()
        periodic[:, :, c] = u

    return np.clip(periodic, 0, 255).astype(np.uint8)


def make_seamless_mat(arr: np.ndarray, mask_fraction: float = 0.06) -> np.ndarray:
    """Основной метод: Blend-база + MAT inpainting на узкой крестообразной маске."""
    import torch
    from iopaint.model.mat import MAT
    from iopaint.schema import HDStrategy, InpaintRequest

    src = arr.astype(np.float32)
    H, W = src.shape[:2]

    dx = _best_offset(src, axis=1)
    dy = _best_offset(src, axis=0)
    seam_x = dx % W
    seam_y = dy % H

    blend = make_seamless_blend(arr)

    mw = max(1, int(W * mask_fraction))
    mh = max(1, int(H * mask_fraction))
    mask = np.zeros((H, W), dtype=np.uint8)
    x0, x1 = max(0, seam_x - mw // 2), min(W, seam_x + mw // 2)
    y0, y1 = max(0, seam_y - mh // 2), min(H, seam_y + mh // 2)
    mask[:, x0:x1] = 255
    mask[y0:y1, :] = 255

    device = torch.device("cpu")
    model = MAT(device)
    cfg = InpaintRequest(hd_strategy=HDStrategy.ORIGINAL)
    result_out = model(blend.astype(np.float32), mask, cfg)
    result = np.clip(result_out, 0, 255).astype(np.uint8)[:, :, ::-1]
    return result.copy()


def tile_image(arr: np.ndarray, n: int = TILE_GRID) -> np.ndarray:
    """Тайлит массив n×n раз."""
    return np.tile(arr, (n, n, 1))


def process_image(img_path: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"Файл  : {img_path}")

    img = Image.open(img_path).convert("RGB")
    arr = np.array(img)
    H, W = arr.shape[:2]
    print(f"Размер: {W} x {H} px")

    stem = os.path.splitext(os.path.basename(img_path))[0]

    print("  [MAT] inpainting...")
    seamless_arr = make_seamless_mat(arr)
    Image.fromarray(seamless_arr).save(
        os.path.join(OUTPUT_SEAMLESS, f"{stem}_seamless.png"), optimize=False
    )
    tiled_arr = tile_image(seamless_arr, TILE_GRID)
    Image.fromarray(tiled_arr).save(
        os.path.join(OUTPUT_TILED, f"{stem}_{TILE_GRID}x{TILE_GRID}.png"),
        optimize=False,
    )
    print(f"  Seamless : output/seamless/{stem}_seamless.png")
    print(f"  Тайлинг  : output/tiled/{stem}_{TILE_GRID}x{TILE_GRID}.png")

    print("  [Blend] ...")
    blend_arr = make_seamless_blend(arr)
    Image.fromarray(blend_arr).save(os.path.join(OUTPUT_COMPARE, f"{stem}_blend.png"))

    print("  [Moisan] ...")
    moisan_arr = make_seamless_periodic(arr)
    Image.fromarray(moisan_arr).save(os.path.join(OUTPUT_COMPARE, f"{stem}_moisan.png"))
    print(f"  Сравнение: output/compare/{stem}_blend.png  /  _moisan.png")


def main() -> None:
    for d in (OUTPUT_SEAMLESS, OUTPUT_TILED, OUTPUT_COMPARE):
        os.makedirs(d, exist_ok=True)

    images = sorted(
        [
            os.path.join(INPUT_DIR, f)
            for f in os.listdir(INPUT_DIR)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
    )

    if not images:
        print("Изображения не найдены в", INPUT_DIR)
        return

    print(f"Найдено изображений: {len(images)}")
    for path in images:
        process_image(path)

    print(f"\n{'=' * 60}")
    print("Готово.")


if __name__ == "__main__":
    main()
