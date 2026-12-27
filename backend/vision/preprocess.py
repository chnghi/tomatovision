import cv2
import numpy as np

def doc_anh(path):
    img =cv2.imread(str(path))

    if img is None:
        raise ValueError("Không đọc được ảnh")
    return img

def resize_anh(img, max_size=1024):
    h, w =img.shape[:2]
    ty_le =max_size / max(h, w)

    if ty_le >= 1:
        return img

    w_moi =max(1, int(w * ty_le))
    h_moi =max(1, int(h * ty_le))

    return cv2.resize(
        img, (w_moi, h_moi),
        interpolation=cv2.INTER_AREA
    )
def tich_chap(img, kernel):
    h, w =  img.shape
    kh, kw =kernel.shape
    a, b = kh // 2, kw // 2
    kernel =  np.flip(kernel)

    pad = np.pad(img, ((a, a), (b, b)), mode="edge")
    out = np.zeros((h, w), dtype=np.float32)
    for x in range(h):
        for y in range(w):
            vung = pad[x:x + kh, y:y + kw]
            out[x, y] =np.sum(vung * kernel)
    return out

def loc_tb(img, t=3):
    kernel =np.ones((t, t)) / (t * t)
    return tich_chap(img, kernel)

def kernel_gauss(n=3, sigma=1):
    if n < 1 or n % 2 == 0 or sigma <= 0:
        raise ValueError("Kernel hoặc sigma không hợp lệ")
    a =n // 2
    kernel =np.zeros((n, n))

    for s in range(-a, a + 1):
        for t in range(-a, a + 1):
            kernel[s + a, t + a] = np.exp(
                -(s**2 + t**2) / (2 * sigma**2)
            )
    return kernel / np.sum(kernel)
def loc_gauss(img, n=3, sigma=1):
    kernel = kernel_gauss(n, sigma)
    return tich_chap(img, kernel)
def loc_trung_vi(img, n=3):
    if img is None or img.ndim != 2:
        raise ValueError("Ảnh đầu vào phải là ảnh xám 2D")
    if n < 1 or n % 2 == 0:
        raise ValueError("Kích thước cửa sổ không hợp lệ")

    h, w = img.shape
    a = n // 2

    pad =np.pad(img, ((a, a), (a, a)), mode="edge")
    out =np.zeros_like(img)

    for x in range(h):
        for y in range(w):
            vung = pad[x:x + n, y:y + n]
            out[x, y] = np.median(vung)
    return out

def loc_anh_mau(img, ham_loc, **tham_so):
    kenh =cv2.split(img)

    out = [
        ham_loc(k, **tham_so)
        for k in kenh
    ]
    return np.clip(
        cv2.merge(out), 0, 255
    ).astype(np.uint8)

def histogram(img, L=256):
    return np.bincount(img.ravel(), minlength=L)
def histogram_chuan(img, L=256):
    hist = histogram(img, L)
    return hist / img.size

def can_bang_hist(img, L=256):
    p = histogram_chuan(img, L)
    cdf =np.cumsum(p)

    lut =np.round((L - 1) * cdf)
    lut = lut.astype(np.uint8)

    return lut[img]
def can_bang_hist_mau(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = can_bang_hist(l)

    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def clahe_mau(img, clip=2.0, grid=(8, 8)):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip,
        tileGridSize=grid
    )
    l =clahe.apply(l)

    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)