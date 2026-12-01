from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm


NUM_BINS = 256


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


@torch.inference_mode()
def evaluate(model, loader, device, *, masks_dir=None):
    model.eval()
    counts = torch.zeros(4, dtype=torch.int64, device=device)
    if masks_dir is not None:
        masks_dir = Path(masks_dir)
        masks_dir.mkdir(parents=True, exist_ok=True)

    for first, second, label, names in tqdm(loader, desc="Evaluating"):
        scores, _ = model(first.to(device), second.to(device))
        prediction = scores > 0.5
        label = label.to(device).bool()
        counts += torch.stack((
            (prediction & label).sum(),
            (prediction & ~label).sum(),
            (~prediction & label).sum(),
            (~prediction & ~label).sum(),
        ))
        if masks_dir is not None:
            images = (prediction[:, 0].to(torch.uint8) * 255).cpu().numpy()
            for name, image in zip(names, images, strict=True):
                Image.fromarray(image).save(masks_dir / f"{name}.png")

    return metrics_from_counts(counts.tolist())


def metrics_from_counts(counts):
    tp, fp, fn, tn = map(int, counts)
    return {
        "iou": _ratio(tp, tp + fp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "oa": _ratio(tp + tn, tp + fp + fn + tn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@torch.inference_mode()
def compare_reliability(full_model, alpha_model, loader, device):
    modes = ("full", "gate_off", "alpha0")
    totals = {mode: np.zeros(4, dtype=np.int64) for mode in modes}
    misses = {mode: np.zeros(NUM_BINS, dtype=np.int64) for mode in modes}
    recovered = {mode: np.zeros(NUM_BINS, dtype=np.int64) for mode in modes[1:]}
    gt_bins = np.zeros(NUM_BINS, dtype=np.int64)

    for first, second, label, _ in tqdm(loader, desc="Evaluating reliability"):
        first, second = first.to(device), second.to(device)
        full_scores, inconsistency = full_model(first, second)
        gate_scores, _ = full_model(first, second, gate_off=True)
        alpha_scores, _ = alpha_model(first, second)
        gt = label[:, 0].bool().numpy()
        full_map = F.interpolate(
            inconsistency[-1], size=gt.shape[-2:], mode="bilinear", align_corners=False
        )[:, 0].cpu().numpy()
        bins = np.minimum((full_map * NUM_BINS).astype(np.int64), NUM_BINS - 1)
        gt_bins += np.bincount(bins[gt], minlength=NUM_BINS)
        base_missed = gt & (full_scores[:, 0] <= 0.5).cpu().numpy()

        for mode, scores in zip(modes, (full_scores, gate_scores, alpha_scores), strict=True):
            pred = (scores[:, 0] > 0.5).cpu().numpy()
            missed = gt & ~pred
            totals[mode] += [(gt & pred).sum(), (~gt & pred).sum(), missed.sum(), (~gt & ~pred).sum()]
            misses[mode] += np.bincount(bins[missed], minlength=NUM_BINS)
            if mode in recovered:
                recovered[mode] += np.bincount(bins[base_missed & pred], minlength=NUM_BINS)

    cutoffs = np.searchsorted(gt_bins.cumsum(), gt_bins.sum() * np.array([0.25, 0.75]))
    low = np.arange(NUM_BINS) <= cutoffs[0]
    high = np.arange(NUM_BINS) >= cutoffs[1]
    low_gt, high_gt = int(gt_bins[low].sum()), int(gt_bins[high].sum())
    report = {
        "pairs": len(loader.dataset),
        "rule": "change probability greater than 0.5",
        "uncertainty": "Finest BCR map of full model, bilinearly upsampled",
        "low_U_bin_max": int(cutoffs[0]),
        "high_U_min": float(cutoffs[1] / NUM_BINS),
        "low_gt": low_gt,
        "high_gt": high_gt,
        "modes": {},
    }
    for mode in modes:
        metrics = metrics_from_counts(totals[mode])
        report["modes"][mode] = {
            "TP": metrics["tp"], "FP": metrics["fp"], "FN": metrics["fn"], "TN": metrics["tn"],
            "recall": metrics["recall"], "precision": metrics["precision"],
            "F1": metrics["f1"], "IoU": metrics["iou"],
            "low_U_FNR": float(misses[mode][low].sum() / max(low_gt, 1)),
            "high_U_FNR": float(misses[mode][high].sum() / max(high_gt, 1)),
            "high_U_FNs_recovered_vs_full": int(recovered[mode][high].sum()) if mode in recovered else 0,
        }
    return report
