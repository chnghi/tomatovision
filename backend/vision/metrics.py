import numpy as np
import cv2

def tinh_boundary_f1(mask, gt, tolerance=2):
    if mask.shape != gt.shape:
        raise ValueError("Hai mask khong cung kich thuoc")

    if tolerance < 0:
        raise ValueError("Tolerance khong hop le")
    a =mask > 0
    b =gt > 0

    if not np.any(a) or not np.any(b):
        return 1.0 if not np.any(a) and not np.any(b) else 0.0

    kernel = np.ones((3, 3), dtype=np.uint8)

    a_erode =cv2.erode(
        a.astype(np.uint8),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    b_erode = cv2.erode(
        b.astype(np.uint8),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    bien_a =a & (a_erode == 0)
    bien_b =b & (b_erode == 0)

    if not np.any(bien_a) or not np.any(bien_b):
        return 0.0

    dist_b = cv2.distanceTransform(
        (~bien_b).astype(np.uint8),
        cv2.DIST_L2,
        3
    )

    dist_a = cv2.distanceTransform(
        (~bien_a).astype(np.uint8),
        cv2.DIST_L2,
        3
    )
    precision = np.mean(dist_b[bien_a] <= tolerance)
    recall = np.mean(dist_a[bien_b] <= tolerance)
    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)

def sai_so_dien_tich(mask, gt):
    if mask.shape != gt.shape:
        raise ValueError("Hai mask khong cung kich thuoc")

    area_gt =np.count_nonzero(gt)
    area_pred =np.count_nonzero(mask)

    if area_gt == 0:
        raise ValueError("Ground Truth rong")

    return abs(area_pred - area_gt) / area_gt

def tinh_iou(mask, gt):
    if mask.shape != gt.shape:
        raise ValueError("Hai mask không cùng kích thước")
    a = mask > 0
    b = gt > 0
    giao = np.count_nonzero(a & b)
    hop = np.count_nonzero(a | b)
    return giao / hop if hop > 0 else 1.0

def tinh_dice(mask, gt):
    if mask.shape != gt.shape:
        raise ValueError("Hai mask không cùng kích thước")

    a =mask > 0
    b =gt > 0

    giao =np.count_nonzero(a & b)
    tong =np.count_nonzero(a) + np.count_nonzero(b)

    return 2 * giao / tong if tong > 0 else 1.0