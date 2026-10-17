"""Verify manifests and one batch, and render one sequence from each class."""
import csv
import json
import math
import torch
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw
from _common import arguments
from src.data.dataset import VideoDataset
from src.data.preprocessing import MEAN, STD
from src.data.split_dataset import verify_sources, verify_splits, SPLITS, prepare_records


def plot_sequence(item, destination):
    frames = item['frames']
    size = frames.shape[-1]
    cols = 4
    canvas = Image.new('RGB', (cols * size, math.ceil(len(frames) / cols) * (size + 24)), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, frame in enumerate(frames):
        rgb = (frame * frame.new_tensor(STD)[:, None, None] + frame.new_tensor(MEAN)[:, None, None]).clamp(0, 1)
        pixels = (rgb.permute(1, 2, 0).numpy() * 255).round().astype('uint8')
        x, y = i % cols * size, i // cols * (size + 24)
        canvas.paste(Image.fromarray(pixels), (x, y))
        draw.text((x + 4, y + size + 4), f"Sample {i + 1} | label {item['label']}", fill='black')
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def main():
    args, config = arguments(__doc__)
    out = args.output_root / 'outputs'
    out.mkdir(parents=True, exist_ok=True)
    result = {'status': 'NOT_VALIDATED'}
    for name in ('real_sequence_sample.png', 'fake_sequence_sample.png'):
        (out / 'plots' / name).unlink(missing_ok=True)
    try:
        validation = json.loads((out / 'split_validation.json').read_text())
        if validation['status'] != 'PASS':
            raise ValueError('No validated dataset splits. Supply videos and run inspect_dataset.py and create_splits.py.')
        with (out / 'dataset_inventory.csv').open(newline='') as f:
            inventory = list(csv.DictReader(f))
        inventory, _ = prepare_records([r for r in inventory if r['readable'] == 'True' and not r['issue']], config)
        lookup = {r['video_path']: r for r in inventory}
        manifests = {}
        for split in SPLITS:
            with (args.output_root / f'data/splits/{split}.csv').open(newline='') as f:
                manifests[split] = []
                for row in csv.DictReader(f):
                    original = lookup[row['video_path']]
                    if any(row[k] != original[k] for k in ('class', 'label')) or original['issue']:
                        raise ValueError('Manifest disagrees with inspected inventory')
                    manifests[split].append(original)
            if {r['class'] for r in manifests[split]} != {'real', 'replay'}:
                raise ValueError(f'{split} must contain both classes')
        verify_splits(manifests)
        flat = [r for rows in manifests.values() for r in rows]
        eligible = {r['video_path'] for r in inventory if r['readable'] == 'True' and not r['issue']}
        if {r['video_path'] for r in flat} != eligible:
            raise ValueError('Splits do not cover the eligible inventory exactly')
        verify_sources(flat)
        d, t = config['data'], config['training']
        dataset = VideoDataset(args.output_root / 'data/splits/train.csv', d['sequence_length'], d['image_size'],
                               d.get('preprocessing', 'whole'), d.get('center_crop_fraction', 1.0))
        loader = DataLoader(dataset, batch_size=t['batch_size'], num_workers=t['num_workers'], shuffle=False)
        batch = next(iter(loader))
        expected = (min(t['batch_size'], len(dataset)), d['sequence_length'], 3, d['image_size'], d['image_size'])
        assert tuple(batch['frames'].shape) == expected
        assert tuple(batch['label'].shape) == (expected[0],)
        assert batch['frames'].dtype == torch.float32 and torch.isfinite(batch['frames']).all()
        assert set(batch['label'].tolist()) <= {0, 1}
        for label, name in ((0, 'real'), (1, 'fake')):
            i = next(i for i, row in enumerate(dataset.rows) if int(row['label']) == label)
            plot_sequence(dataset[i], out / 'plots' / f'{name}_sequence_sample.png')
        result = {'status': 'PASS', 'frames_shape': list(batch['frames'].shape),
                  'labels_shape': list(batch['label'].shape), 'tensor_min': batch['frames'].min().item(),
                  'tensor_max': batch['frames'].max().item(), 'labels': batch['label'].tolist(),
                  'paths': batch['video_path'], 'tensor_memory_mib': batch['frames'].numel()*batch['frames'].element_size()/1024**2,
                  'num_workers': t['num_workers']}
    except (OSError, ValueError, KeyError, StopIteration, AssertionError, RuntimeError) as exc:
        result['error'] = str(exc)
    (out / 'dataloader_validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'PASS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
