"""Reusable reproducible training/evaluation and checkpoint primitives."""
import os
import random
from pathlib import Path
import numpy as np
import torch
from src.evaluation.metrics import binary_metrics


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    # MPS may not provide deterministic kernels for every operation; warnings remain visible.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def configure_stage(model, stage, first_unfrozen=11):
    if stage == 'A':
        model.set_backbone_frozen(True)
    elif stage == 'B':
        model.set_backbone_frozen(False)
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        if not 0 < first_unfrozen < len(model.backbone.features):
            raise ValueError('Partial fine-tuning must leave an initial frozen portion')
        for p in model.backbone.features[first_unfrozen:].parameters():
            p.requires_grad_(True)
    else:
        raise ValueError('Stage must be A or B')
    return [name for name, p in model.backbone.named_parameters() if p.requires_grad]


def make_optimizer(model, settings):
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    head = [p for name, p in model.named_parameters() if not name.startswith('backbone.') and p.requires_grad]
    groups = [{'params': head, 'lr': settings['head_lr'], 'name': 'head'}]
    if backbone:
        groups.insert(0, {'params': backbone, 'lr': settings['backbone_lr'], 'name': 'backbone'})
    return torch.optim.AdamW(groups, weight_decay=settings['weight_decay'])


def train_epoch(model, loader, optimizer, device):
    model.train()
    # Keep all pretrained BN statistics fixed in A and B; trainable BN affine weights
    # in the final blocks still receive gradients. Avoid small-batch running-stat drift.
    model.backbone.eval()
    loss_sum, correct, n = 0., 0, 0
    for batch in loader:
        frames = batch['frames'].to(device)
        labels = batch['label'].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(frames)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss; device/experiment will not silently change')
        loss.backward()
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise RuntimeError('Nonfinite gradient')
        optimizer.step()
        loss_sum += float(loss.detach()) * len(labels)
        correct += int((logits.detach().argmax(1) == labels).sum())
        n += len(labels)
    if not n:
        raise ValueError('Empty training loader')
    return {'loss': loss_sum / n, 'accuracy': correct / n, 'n': n}


def evaluate(model, loader, device):
    model.eval()
    rows, loss_sum = [], 0.
    with torch.inference_mode():
        for batch in loader:
            labels = batch['label'].to(device)
            logits = model(batch['frames'].to(device))
            loss = torch.nn.functional.cross_entropy(logits, labels, reduction='sum')
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError('Nonfinite evaluation output')
            loss_sum += float(loss)
            probs = logits.softmax(1).cpu()
            for path, label, probability in zip(batch['video_path'], labels.cpu().tolist(), probs.tolist()):
                rows.append({'video_path': path, 'true_label': label,
                             'predicted_label': int(probability[1] > probability[0]),
                             'prob_real': probability[0], 'prob_replay': probability[1]})
    metrics = binary_metrics([r['true_label'] for r in rows], [r['predicted_label'] for r in rows])
    metrics['loss'] = loss_sum / len(rows)
    return metrics, rows


def save_checkpoint(path, model, metadata, optimizer=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}, **metadata}
    if optimizer is not None:
        payload['optimizer_state_dict'] = optimizer.state_dict()
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, model):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(payload['state_dict'], strict=True)
    return payload


def selection_key(result):
    m = result['validation_metrics']
    return (m['acer'], -m['f1'], m['loss'], result['parameter_count'], result['experiment_id'])
