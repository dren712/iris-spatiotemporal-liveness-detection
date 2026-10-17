from pathlib import Path
import yaml

PROJECT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    with open(path or PROJECT / 'configs/config.yaml') as f:
        config = yaml.safe_load(f)
    d = config['data']
    for key in ('sequence_length', 'image_size'):
        if not isinstance(d[key], int) or d[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    ratios = [d[f'{s}_ratio'] for s in ('train', 'val', 'test')]
    if any(x <= 0 for x in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError('Split ratios must be positive and sum to one')
    if config['labels'] != {'real': 0, 'replay': 1}:
        raise ValueError('Labels must be real=0, replay=1')
    return config
