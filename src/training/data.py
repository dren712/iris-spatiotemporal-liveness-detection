"""Split-specific immutable pixel caches and sequence-consistent training augmentation."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF, InterpolationMode
from src.data.dataset import VideoDataset
from src.data.preprocessing import MEAN, STD
from src.data.split_dataset import prepare_records, verify_splits, verify_sources


def verify_existing_splits(root, config):
    root = Path(root)
    with (root / 'outputs/dataset_inventory.csv').open(newline='') as f:
        inventory = list(csv.DictReader(f))
    verify_sources(inventory)  # Hash verification only; no test decoding/inference.
    unique, _ = prepare_records(inventory, config)
    lookup = {r['video_path']: r for r in unique}
    splits, digests = {}, {}
    for name, expected in [('train',160),('val',34),('test',34)]:
        path = root / f'data/splits/{name}.csv'
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != expected:
            raise ValueError(f'{name}: expected {expected} records')
        for row in rows:
            original = lookup.get(row['video_path'])
            if original is None or any(row[k] != original[k] for k in ('class','label')):
                raise ValueError('Manifest includes excluded video or inconsistent label')
        splits[name] = [lookup[r['video_path']] for r in rows]
    audit = verify_splits(splits)
    if {r['video_path'] for rows in splits.values() for r in rows} != set(lookup):
        raise ValueError('Manifests do not exactly cover the unique eligible dataset')
    audit['manifest_sha256'] = digests
    audit['cache_policy'] = 'Phase 4 RGB pixel caches are keyed by source hash, preprocessing, and split; no cross-split cache reuse.'
    return splits, audit


class SequenceTransform:
    def __init__(self, training=False, rotation_degrees=5., brightness=0.1, contrast=0.1):
        self.training = training
        self.rotation, self.brightness, self.contrast = rotation_degrees, brightness, contrast

    def __call__(self, pixels):
        frames = pixels.float() / 255
        if self.training:
            # Draw once per sequence, apply identically to all frames.
            angle = float(torch.empty(()).uniform_(-self.rotation, self.rotation))
            brightness = float(torch.empty(()).uniform_(1-self.brightness, 1+self.brightness))
            contrast = float(torch.empty(()).uniform_(1-self.contrast, 1+self.contrast))
            frames = TF.rotate(frames, angle, interpolation=InterpolationMode.BILINEAR, fill=list(MEAN))
            frames = TF.adjust_brightness(frames, brightness)
            frames = TF.adjust_contrast(frames, contrast)
        mean = frames.new_tensor(MEAN)[None,:,None,None]
        std = frames.new_tensor(STD)[None,:,None,None]
        return (frames - mean) / std


class CachedVideoDataset(Dataset):
    """Wrap the unchanged Phase 2 Dataset; never cache augmented frames or CNN features."""
    def __init__(self, root, split, config, records, training=False):
        if split not in ('train','val','test') or training and split != 'train':
            raise ValueError('Random augmentation is permitted only for train')
        self.root, self.split = Path(root), split
        d = config['data']
        self.base = VideoDataset(self.root/f'data/splits/{split}.csv', d['sequence_length'],d['image_size'],
                                 d.get('preprocessing','whole'),d.get('center_crop_fraction',1.0))
        self.records = {r['video_path']: r for r in records}
        aug = config['phase4']['augmentation']
        self.transform = SequenceTransform(training, **aug)
        settings = {k:d.get(k) for k in ['sequence_length','image_size','preprocessing','center_crop_fraction']}
        self.cache_root = self.root/'data/processed/phase4'/split
        self.settings_hash = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:16]
        self.shape = (d['sequence_length'],3,d['image_size'],d['image_size'])

    def cache_path(self,index):
        row = self.base.rows[index]
        sha = self.records[row['video_path']]['sha256']
        return self.cache_root/f'{self.settings_hash}_{sha}.pt'

    def prepare(self):
        self.cache_root.mkdir(parents=True,exist_ok=True)
        for i in range(len(self)):
            path = self.cache_path(i)
            if not path.exists():
                frame = self.base[i]['frames']
                pixels = ((frame * frame.new_tensor(STD)[None,:,None,None] +
                           frame.new_tensor(MEAN)[None,:,None,None]) * 255).round().clamp(0,255).to(torch.uint8)
                temporary=path.with_suffix('.tmp')
                torch.save(pixels,temporary)
                temporary.replace(path)
            if (i+1)%20==0 or i+1==len(self):
                print(f'Cache {self.split}: {i+1}/{len(self)}',flush=True)
        # No random augmentation is saved; fingerprint all artifacts once after preparation.
        manifest = {str(self.cache_path(i)): hashlib.sha256(self.cache_path(i).read_bytes()).hexdigest() for i in range(len(self))}
        (self.cache_root/'cache_manifest.json').write_text(json.dumps(manifest,indent=2))

    def __len__(self):
        return len(self.base)

    def __getitem__(self,index):
        pixels=torch.load(self.cache_path(index),map_location='cpu',weights_only=True)
        if pixels.dtype != torch.uint8 or tuple(pixels.shape)!=self.shape:
            raise ValueError('Invalid cached sequence')
        row=self.base.rows[index]
        return {'frames':self.transform(pixels),'label':int(row['label']),'video_path':row['video_path']}
