"""Binary video metrics: Replay=1 (attack), Real=0 (bona fide)."""
import csv
from pathlib import Path
import numpy as np


def binary_metrics(truth, predicted):
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if truth.ndim != 1 or truth.shape != predicted.shape or not truth.size:
        raise ValueError('Nonempty matching one-dimensional labels required')
    if not np.isin(truth, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError('Labels must be 0 or 1')
    tn = int(((truth == 0) & (predicted == 0)).sum())
    fp = int(((truth == 0) & (predicted == 1)).sum())
    fn = int(((truth == 1) & (predicted == 0)).sum())
    tp = int(((truth == 1) & (predicted == 1)).sum())
    if not tn + fp or not tp + fn:
        raise ValueError('Both ground-truth classes required for APCER/BPCER')
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    apcer, bpcer = fn / (tp + fn), fp / (tn + fp)
    return {'accuracy': (tn + tp) / len(truth), 'precision': precision, 'recall': recall,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            'specificity': specificity, 'apcer': apcer, 'bpcer': bpcer, 'acer': (apcer + bpcer) / 2,
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'confusion_matrix': [[tn, fp], [fn, tp]],
            'n': len(truth)}


def write_predictions(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['video_path', 'true_label', 'predicted_label', 'prob_real', 'prob_replay']
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
