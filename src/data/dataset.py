import csv
from pathlib import Path
import torch
from torch.utils.data import Dataset
from .preprocessing import FramePreprocessor
from .video_reader import read_sequence


class VideoDataset(Dataset):
    def __init__(self, csv_path, sequence_length=16, image_size=224, mode='whole', center_crop_fraction=1.0, roi=None):
        csv_path = Path(csv_path).resolve()
        with csv_path.open(newline='') as f:
            self.rows = list(csv.DictReader(f))
        self.sequence_length = sequence_length
        self.transform = FramePreprocessor(image_size, mode, center_crop_fraction, roi)
        seen = set()
        for row in self.rows:
            path = Path(row['video_path'])
            path = (csv_path.parent / path).resolve() if not path.is_absolute() else path.resolve()
            row['video_path'] = str(path)
            if str(path) in seen:
                raise ValueError(f'Duplicate path: {path}')
            seen.add(str(path))
            if not path.is_file():
                raise FileNotFoundError(path)
            if row['class'] not in ('real', 'replay') or int(row['label']) != {'real': 0, 'replay': 1}[row['class']]:
                raise ValueError(f'Invalid class/label: {row}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        frames = read_sequence(row['video_path'], self.sequence_length, self.transform)
        return {'frames': torch.stack(frames), 'label': int(row['label']), 'video_path': row['video_path']}
