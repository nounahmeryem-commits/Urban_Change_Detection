import numpy as np, cv2, json, joblib
from pathlib import Path
from functools import lru_cache
from skimage.exposure import match_histograms
ML_SCALE=2

def compute_improved_difference(A, B):

    B_matched = match_histograms(
        B, A, channel_axis=-1
    ).astype(np.float32)

    A_blur = cv2.GaussianBlur(A, (5, 5), 0)
    B_blur = cv2.GaussianBlur(B_matched, (5, 5), 0)

    return np.mean(np.abs(B_blur - A_blur), axis=2)

def predict_improved(diff_map, threshold):

    pred = (diff_map > threshold).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)

    pred = cv2.morphologyEx(
        pred, cv2.MORPH_OPEN, kernel
    )

    pred = cv2.morphologyEx(
        pred, cv2.MORPH_CLOSE, kernel
    )

    return pred

def normalize_illumination(reference, target):

    reference = np.clip(reference, 0, 255).astype(np.uint8)
    target = np.clip(target, 0, 255).astype(np.uint8)

    lab_ref = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB)
    lab_target = cv2.cvtColor(target, cv2.COLOR_RGB2LAB)

    L_ref = lab_ref[:, :, 0].astype(np.float32)
    L_target = lab_target[:, :, 0].astype(np.float32)

    # Match brightness mean and standard deviation
    L_normalized = (
        (L_target - L_target.mean())
        / (L_target.std() + 1e-6)
    ) * L_ref.std() + L_ref.mean()

    lab_target[:, :, 0] = np.clip(
        L_normalized, 0, 255
    ).astype(np.uint8)

    return cv2.cvtColor(lab_target, cv2.COLOR_LAB2RGB)

def illumination_difference(image_A, image_B):

    T1 = np.asarray(image_A, dtype=np.uint8)
    T2 = np.asarray(image_B, dtype=np.uint8)

    T2_norm = normalize_illumination(T1, T2)

    return np.mean(
        np.abs(
            T1.astype(np.float32) -
            T2_norm.astype(np.float32)
        ),
        axis=2
    )

def combined_prediction(normalized_difference,
                        threshold,
                        kernel_size=3):

    mask = (normalized_difference > threshold).astype(np.uint8)

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    return mask

def ml_mean(x, k):
    return cv2.blur(x, (k, k))

def ml_std(x, k):
    mean = ml_mean(x, k)
    return np.sqrt(np.maximum(ml_mean(x*x, k) - mean*mean, 0))

def ml_zscore(x):
    return (x - x.mean()) / (x.std() + 1e-4)

def ml_features(a, b, scale=ML_SCALE):
    h, w = a.shape[:2]
    size = (w // scale, h // scale)
    a = cv2.resize(a, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    b = cv2.resize(b, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    # RGB and LAB color cues (symmetric between dates)
    lab_a = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    lab_b = cv2.cvtColor(b, cv2.COLOR_RGB2LAB)
    la, lb = lab_a[..., 0] / 100, lab_b[..., 0] / 100
    za, zb = ml_zscore(la), ml_zscore(lb)
    rgb_diff = np.abs(a - b)
    chroma_diff = np.linalg.norm(lab_a[..., 1:] - lab_b[..., 1:], axis=2) / 100

    # Edge strength at both dates
    def edges(x):
        dx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(dx, dy)

    ga, gb = edges(la), edges(lb)
    intensity_diff = np.abs(za - zb)
    features = [*np.moveaxis(rgb_diff, -1, 0), chroma_diff, np.abs(la-lb),
                intensity_diff, np.minimum(la,lb), np.maximum(la,lb),
                np.minimum(ga,gb), np.maximum(ga,gb), np.abs(ga-gb)]

    for k in [3, 7, 15]:
        ma, mb = ml_mean(za,k), ml_mean(zb,k)
        sa, sb = ml_std(za,k), ml_std(zb,k)
        # Local normalized correlation reduces sensitivity to light changes.
        cov = ml_mean(za*zb,k) - ma*mb
        corr = np.clip(cov/(sa*sb+1e-4), -1, 1)
        features.extend([ml_mean(intensity_diff,k), np.abs(ma-mb),
                         np.minimum(sa,sb), np.maximum(sa,sb),
                         np.abs(sa-sb), 1-corr,
                         ml_mean(np.abs(ga-gb),k),
                         ml_mean(chroma_diff,k)])

    return np.stack(features,axis=-1).astype(np.float32)
@lru_cache(maxsize=2)
def _load(path):
    return joblib.load(path)

def predict(T1,T2,method="Optimized Combined Baseline",threshold=None,kernel_size=None):
    a,b=np.asarray(T1),np.asarray(T2)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3:
        raise ValueError("Aligned RGB images required")
    base=Path(__file__).parent
    cfg=json.loads((base/"inference_config.json").read_text())[method]
    t=cfg["threshold"] if threshold is None else threshold
    k=cfg["kernel_size"] if kernel_size is None else kernel_size
    a,b=a.astype(np.uint8),b.astype(np.uint8)
    if method in ("Original Baseline","Optimized Baseline"):
        return (np.mean(np.abs(a.astype(np.float32)-b.astype(np.float32)),axis=2)>t).astype(np.uint8)
    if method=="Improved Baseline":
        return predict_improved(compute_improved_difference(a.astype(np.float32),b.astype(np.float32)),t)
    if method=="Illumination Normalized Baseline":
        return (illumination_difference(a,b)>t).astype(np.uint8)
    if method=="Optimized Combined Baseline":
        return combined_prediction(illumination_difference(a,b),t,k)
    if method=="Multi-scale Feature Gradient Boosting":
        f=ml_features(a,b,scale=cfg["scale"])
        h,w,d=f.shape
        p=_load(str(base/"feature_boosting"/"feature_boosting.joblib")).predict_proba(f.reshape(-1,d))[:,1].reshape(h,w).astype(np.float32)
        p=cv2.resize(p,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR)
        m=(p>=t).astype(np.uint8)
        if k>1:
            kernel=np.ones((k,k),np.uint8)
            m=cv2.morphologyEx(m,cv2.MORPH_OPEN,kernel)
            m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,kernel)
        return m
    raise ValueError(method)
