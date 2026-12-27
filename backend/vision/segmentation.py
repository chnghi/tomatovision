import cv2
import numpy as np
from backend.vision.preprocess import histogram_chuan

def phan_nguong(img, T):
    return np.where(img > T, 255, 0).astype(np.uint8)
def tim_nguong_otsu(img):
    if img.min() == img.max():
        return int(img.min())
    p = histogram_chuan(img)
    muc_xam = np.arange(256)

    w = np.cumsum(p)
    m = np.cumsum(muc_xam * p)

    T =0
    max_var = -1

    for t in range(int(img.min()) + 1, int(img.max()) + 1):
        w0 = w[t - 1]
        w1 = 1 - w0

        if w0 <= 0 or w1 <= 0:
            continue

        mu0 = m[t - 1] / w0
        mu1 = (m[-1] - m[t - 1]) / w1

        var = w0 * w1 * (mu0 - mu1)**2

        if var > max_var:
            max_var = var
            T = t - 1

    return T


def phan_nguong_otsu(img):
    T = tim_nguong_otsu(img)
    return T, phan_nguong(img, T)
def phan_doan_hsv(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]

    if s.min() == s.max():
        return np.zeros_like(s)

    _, mask =phan_nguong_otsu(s)
    return mask

def tinh_chroma(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    a =lab[:, :, 1].astype(np.float32) - 128
    b =lab[:, :, 2].astype(np.float32) - 128
    c =np.sqrt(a**2 + b**2)

    return np.clip(np.round(c), 0, 255).astype(np.uint8)

def phan_doan_lab(img):
    c = tinh_chroma(img)

    if c.min() == c.max():
        return np.zeros_like(c)

    _, mask = phan_nguong_otsu(c)
    return mask
def co_anh(mask, n=3):
    kernel =np.ones((n, n), dtype=np.uint8)
    return cv2.erode(mask, kernel, iterations=1)

def gian_anh(mask, n=3):
    kernel =np.ones((n, n), dtype=np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)

def mo_anh(mask, n=3):
    return gian_anh(co_anh(mask, n), n)

def dong_anh(mask, n=3):
    return co_anh(gian_anh(mask, n), n)

def lap_lo(mask):
    pad = np.pad(mask, 1, mode="constant")
    cv2.floodFill(pad, None, (0, 0), 255)
    lo = cv2.bitwise_not(pad[1:-1, 1:-1])

    return cv2.bitwise_or(mask, lo)

def lam_sach_mask(mask, n=3):
    mask =mo_anh(mask, n)
    mask =dong_anh(mask, n)
    mask =lap_lo(mask)
    return mask

def lay_bien(mask, n=3):
    kernel = np.ones((n, n), dtype=np.uint8)

    co = cv2.erode(
        mask, kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    return cv2.subtract(mask, co)

def lay_vung_lon_nhat(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if n <= 1:
        return np.zeros_like(mask)
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    return np.where(
        labels == idx, 255, 0
    ).astype(np.uint8)

def lay_contour(mask):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    return max(contours, key=cv2.contourArea)
def phan_doan_ca_chua(img, pp="lab", n=3):
    if pp == "hsv":
        mask = phan_doan_hsv(img)

    elif pp == "lab":
        mask = phan_doan_lab(img)
    else:
        raise ValueError("Phương pháp không hợp lệ")

    mask =lam_sach_mask(mask, n)
    mask =lay_vung_lon_nhat(mask)

    return mask
def phan_vung_moc_lab(img, T=25):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab =lab.astype(np.float32)
    h, w = lab.shape[:2]

    x, y = w // 2, h // 2
    mau_moc = lab[y, x]

    kc = np.linalg.norm(
        lab - mau_moc, axis=2
    )
    ung_vien = (kc <= T).astype(np.uint8)

    #tim vung lien thong chua seed
    _, nhan = cv2.connectedComponents(
        ung_vien, connectivity=8
    )
    id_vung = nhan[y, x]

    return np.where(
        nhan == id_vung, 255, 0
    ).astype(np.uint8)

def tao_anh_watershed(img, mode="bgr"):
    if mode == "bgr":
        return img.copy()

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    if mode == "lab":
        return lab
    if mode == "gradient_l":
        channels = [lab[:, :, 0]]

    elif mode == "gradient_lab":
        channels = list(cv2.split(lab))

    else:
        raise ValueError("Che do Watershed khong hop le")

    gradient =np.zeros(
        img.shape[:2], dtype=np.float32
    )

    for channel in channels:
        gx = cv2.Sobel(
            channel, cv2.CV_32F, 1, 0, ksize=3
        )
        gy = cv2.Sobel(
            channel, cv2.CV_32F, 0, 1, ksize=3
        )
        mag = cv2.magnitude(gx, gy)

        np.maximum(gradient, mag, out=gradient)

    gradient = cv2.normalize(
        gradient, None, 0, 255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    return cv2.cvtColor(
        gradient, cv2.COLOR_GRAY2BGR
    )

def phan_doan_watershed(
    img, fg_pct=6, bg_pct=2, image_mode="bgr"
):
    if img is None or img.size == 0:
        raise ValueError("Anh dau vao rong")

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Anh phai co 3 kenh BGR")

    if img.dtype != np.uint8:
        raise ValueError("Anh phai co kieu uint8")

    if not (0 < fg_pct < 100 and 0 < bg_pct < 50):
        raise ValueError("Ti le Marker khong hop le")

    h, w = img.shape[:2]
    canh = min(h, w)

    fg = max(1, round(canh * fg_pct / 100))
    bg = max(1, round(canh * bg_pct / 100))

    markers = np.zeros((h, w), dtype=np.int32)

    markers[:bg, :bg] = 1
    markers[:bg, w-bg:] = 1
    markers[h-bg:, :bg] = 1
    markers[h-bg:, w-bg:] = 1

    x1 = (w - fg) // 2
    y1 = (h - fg) // 2
    x2 = x1 + fg
    y2 = y1 + fg

    if np.any(markers[y1:y2, x1:x2] == 1):
        raise ValueError("Marker bi trung nhau")

    markers[y1:y2, x1:x2] = 2
    anh_ws = tao_anh_watershed(img, image_mode)
    markers = cv2.watershed(
        anh_ws, markers
    )

    return np.where(
        markers == 2, 255, 0
    ).astype(np.uint8)

def phan_doan_watershed_dt(
    img,
    source="hsv",
    dist_ratio=0.4,
    kernel_size=3
):
    if img is None or img.size == 0:
        raise ValueError("Anh dau vao rong")

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Anh phai co 3 kenh BGR")

    if img.dtype != np.uint8:
        raise ValueError("Anh phai co kieu uint8")

    if source not in ("hsv", "lab"):
        raise ValueError("Source khong hop le")

    if not (0 < dist_ratio < 1):
        raise ValueError("Dist ratio khong hop le")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel khong hop le")

    if source == "hsv":
        candidate = phan_doan_hsv(img)
    else:
        candidate = phan_doan_lab(img)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )
    opening = cv2.morphologyEx(
        candidate,
        cv2.MORPH_OPEN,
        kernel
    )
    if np.count_nonzero(opening) == 0:
        return np.zeros(img.shape[:2], dtype=np.uint8)

    dist = cv2.distanceTransform(
        opening,
        cv2.DIST_L2,
        5
    )

    max_dist = float(dist.max())

    if max_dist <= 0:
        return np.zeros(img.shape[:2], dtype=np.uint8)

    _, sure_fg = cv2.threshold(
        dist,
        dist_ratio * max_dist,
        255,
        cv2.THRESH_BINARY
    )
    sure_fg =sure_fg.astype(np.uint8)
    sure_bg =cv2.dilate(
        opening,
        kernel,
        iterations=2
    )
    unknown = cv2.subtract(
        sure_bg,
        sure_fg
    )
    n, markers = cv2.connectedComponents(sure_fg)
    if n <= 1:
        return np.zeros(img.shape[:2], dtype=np.uint8)
    markers =markers.astype(np.int32) + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(
        img.copy(),
        markers
    )

    mask = np.where(
        markers > 1,
        255,
        0
    ).astype(np.uint8)
    return mask
