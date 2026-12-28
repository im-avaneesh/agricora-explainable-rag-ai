"""Temperature scaling and the confidence threshold. Fitted on validation data only."""
import numpy as np


def apply_temperature(probs, temperature):
    """Rescale softmax outputs. log(p) equals the logits up to a constant, which softmax ignores."""
    logits = np.log(np.clip(np.asarray(probs, np.float64), 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=-1, keepdims=True)
    out = np.exp(logits)
    return out / out.sum(axis=-1, keepdims=True)


def nll(probs, y):
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def fit_temperature(probs, y):
    grid = np.arange(0.5, 5.001, 0.01)
    return float(grid[int(np.argmin([nll(apply_temperature(probs, t), y) for t in grid]))])


def ece(probs, y, bins=15):
    """Expected calibration error: average gap between confidence and accuracy."""
    confidence, correct = probs.max(1), probs.argmax(1) == y
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(abs(confidence[which == b].mean() - correct[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def pick_threshold(probs, y, target):
    """Lowest threshold whose accepted predictions reach the target accuracy."""
    confidence, correct = probs.max(1), probs.argmax(1) == y
    for threshold in np.arange(0.0, 1.0, 0.01):
        accepted = confidence >= threshold
        if accepted.any() and correct[accepted].mean() >= target:
            return round(float(threshold), 2)
    return 0.99
