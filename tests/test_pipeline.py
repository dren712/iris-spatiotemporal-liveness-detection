import csv
import numpy as np
import pytest
import torch
import cv2
from torch.utils.data import DataLoader
from src.data.frame_sampler import uniform_indices
from src.data.preprocessing import FramePreprocessor, MEAN, STD
from src.data.video_reader import read_sequence, inspect_video
from src.data.dataset import VideoDataset
from src.data.split_dataset import make_splits, verify_splits


def video(path, n=25):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (32, 24))
    assert writer.isOpened()
    for i in range(n):
        writer.write(np.full((24, 32, 3), i * 8 % 255, np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize('n', [1, 2, 7, 16, 17, 120])
@pytest.mark.parametrize('length', [16, 32])
def test_sampler(n, length):
    idx = uniform_indices(n, length)
    assert len(idx) == length and idx[0] == 0 and idx[-1] == n - 1
    assert (np.diff(idx) >= 0).all()
    assert ((idx >= 0) & (idx < n)).all()


def test_empty_sampler():
    with pytest.raises(ValueError):
        uniform_indices(0)


@pytest.mark.parametrize('n', [1, 5, 25])
def test_decode(tmp_path, n):
    p = video(tmp_path / 'sample.avi', n)
    info = inspect_video(p)
    assert info['readable_frames'] == n and info['issue'] == ''
    frames = read_sequence(p)
    assert len(frames) == 16
    assert abs(frames[0].mean()) < 3
    assert abs(frames[-1].mean() - (n - 1) * 8) < 3


def test_corrupt(tmp_path):
    p = tmp_path / 'bad.mp4'
    p.write_bytes(b'not a video')
    assert not inspect_video(p)['readable']
    with pytest.raises(ValueError, match='No readable frames'):
        read_sequence(p)


def test_color_normalization():
    frame = np.zeros((10, 20, 3), np.uint8)
    frame[:, :, 2] = 255
    out = FramePreprocessor()(frame)
    expected = (torch.tensor([1., 0., 0.]) - torch.tensor(MEAN)) / torch.tensor(STD)
    assert out.shape == (3, 224, 224)
    assert torch.allclose(out[:, 0, 0], expected)


def records(n=20):
    return [dict(video_path=f'/{cls}_{i}.avi', filename=f'{cls}_{i}.avi', sha256=f'hash_{cls}_{i}',
                 **{'class': cls}, label=label, subject_id='')
            for cls, label in [('real', 0), ('replay', 1)] for i in range(n)]


def test_splits():
    rows = records()
    result = make_splits(rows)
    assert result == make_splits(list(reversed(rows)))
    assert [len(r) for r in result.values()] == [28, 6, 6]
    assert verify_splits(result)['status'] == 'PASS'
    assert len({r['video_path'] for s in result.values() for r in s}) == 40


@pytest.mark.parametrize('key', ['sha256', 'filename', 'video_path'])
def test_duplicate_rejection(key):
    rows = records()
    rows[-1][key] = rows[0][key]
    with pytest.raises(ValueError, match='Duplicate'):
        make_splits(rows)


def test_small_class():
    with pytest.raises(ValueError):
        make_splits(records(2))


def test_subject_split():
    rows = records()
    for row in rows:
        row['subject_id'] = row['filename'].split('_')[1].split('.')[0]
    result = make_splits(rows)
    assert verify_splits(result)['status'] == 'PASS'
    assert result == make_splits(rows)


def test_dataset_batch(tmp_path):
    rows = []
    for i in range(4):
        p = video(tmp_path / f'{i}.avi', i + 1)
        rows.append(dict(video_path=str(p), **{'class': 'real' if i % 2 == 0 else 'replay'}, label=i % 2))
    manifest = tmp_path / 'train.csv'
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['video_path', 'class', 'label'])
        writer.writeheader()
        writer.writerows(rows)
    dataset = VideoDataset(manifest)
    batch = next(iter(DataLoader(dataset, batch_size=4, num_workers=2)))
    assert batch['frames'].shape == (4, 16, 3, 224, 224)
    assert batch['label'].shape == (4,)
    assert torch.isfinite(batch['frames']).all()


def test_pair_isolation():
    rows = records()
    for row in rows:
        row['pair_id'] = row['filename'].split('_')[1].split('.')[0]
    result = make_splits(rows)
    assert verify_splits(result)['status'] == 'PASS'
    assert [len(v) for v in result.values()] == [28, 6, 6]
    for split in result.values():
        assert len({r['pair_id'] for r in split}) * 2 == len(split)


def test_dedup_retains_alias_pair_links():
    from src.data.split_dataset import prepare_records
    rows = records()
    # real_0 and real_1 duplicate, so their replay partners must stay together.
    rows[1]['sha256'] = rows[0]['sha256']
    config = {'data': {'pair_regex': r'_(?P<pair>[0-9]+)'}}
    clean, excluded = prepare_records(rows, config)
    assert len(clean) == 39 and len(excluded) == 1
    related = [r for r in clean if r['filename'] in ('real_0.avi', 'replay_0.avi', 'replay_1.avi')]
    assert len({r['group_id'] for r in related}) == 1
    splits = make_splits(clean)
    assert verify_splits(splits)['status'] == 'PASS'
    assert any(all(r in split for r in related) for split in splits.values())


def test_conflicting_duplicate_labels():
    from src.data.split_dataset import prepare_records
    rows = records()
    rows[-1]['sha256'] = rows[0]['sha256']
    with pytest.raises(ValueError, match='conflicting'):
        prepare_records(rows, {'data': {}})
