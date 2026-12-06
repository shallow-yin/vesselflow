import numpy as np


def binary_metrics(prediction, target, topology=True):
    prediction, target = np.asarray(prediction, dtype=bool), np.asarray(target, dtype=bool)
    intersection = np.logical_and(prediction, target).sum()
    total = prediction.sum() + target.sum()
    result = {"dice": float(2 * intersection / total) if total else 1.0}
    if topology:
        from skimage.morphology import skeletonize
        sk_pred, sk_target = skeletonize(prediction), skeletonize(target)
        precision = (sk_pred & target).sum() / max(1, sk_pred.sum())
        sensitivity = (sk_target & prediction).sum() / max(1, sk_target.sum())
        result["cldice"] = float(2 * precision * sensitivity / max(1e-8, precision + sensitivity))
        if not total:
            result["cldice"] = 1.0
    return result
