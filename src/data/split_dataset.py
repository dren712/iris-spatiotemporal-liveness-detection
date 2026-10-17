"""Deterministic video splits; fail closed on duplicates and invalid inventories."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import numpy as np
from .video_reader import sha256

SPLITS = ('train', 'val', 'test')


def duplicate_groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row['video_path'])
    return [paths for paths in groups.values() if len(paths) > 1]


def audit(rows):
    return {key: duplicate_groups(rows, key) for key in ('video_path', 'filename', 'sha256')}


def allocate(n, ratios):
    if n < 3:
        raise ValueError('Each class needs at least three independent videos/groups')
    raw = np.asarray(ratios) * n
    sizes = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - sizes), kind='stable')[:n - sizes.sum()]:
        sizes[i] += 1
    for i in range(3):
        if sizes[i] == 0:
            donor = int(np.argmax(sizes))
            sizes[donor] -= 1
            sizes[i] += 1
    return sizes.tolist()


def make_splits(rows, ratios=(.7, .15, .15), seed=42):
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError('Ratios must be positive and sum to one')
    if not rows:
        raise ValueError('No eligible videos. Supply the actual Real/Replay video dataset.')
    if any(audit(rows).values()):
        raise ValueError('Duplicate path, filename or SHA-256 detected; review inventory before splitting')
    if {r['class'] for r in rows} != {'real', 'replay'}:
        raise ValueError('Both real and replay classes are required')
    for r in rows:
        if int(r['label']) != {'real': 0, 'replay': 1}[r['class']]:
            raise ValueError('Invalid class/label mapping')
    rng = random.Random(seed)
    result = {s: [] for s in SPLITS}
    subjects = [r.get('group_id') or r.get('subject_id') or r.get('pair_id', '') for r in rows]
    if any(subjects):
        if not all(subjects):
            raise ValueError('Subject IDs must cover all eligible videos')
        groups = defaultdict(list)
        for r in rows:
            groups[r.get('group_id') or r.get('subject_id') or r['pair_id']].append(r)
        keys = sorted(groups)
        sizes = allocate(len(keys), ratios)
        target = np.asarray(ratios)[:, None] * np.array([sum(r['class'] == c for r in rows) for c in ('real', 'replay')])
        best, best_score = None, float('inf')
        # Seeded search for a class-balanced partition while keeping subjects intact.
        for _ in range(2000):
            rng.shuffle(keys)
            candidate, offset = {}, 0
            for s, size in zip(SPLITS, sizes):
                candidate[s] = [r for k in keys[offset:offset + size] for r in groups[k]]
                offset += size
            counts = np.array([[sum(r['class'] == c for r in candidate[s]) for c in ('real', 'replay')] for s in SPLITS])
            score = float(np.sum(((counts - target) / np.maximum(target, 1)) ** 2))
            if (counts > 0).all() and score < best_score:
                best, best_score = candidate, score
        if best is None:
            raise ValueError('Unable to form subject-independent splits with both classes; more subjects may be needed')
        result = best
    else:
        for cls in ('real', 'replay'):
            group = sorted((r for r in rows if r['class'] == cls), key=lambda r: r['video_path'])
            rng.shuffle(group)
            offset = 0
            for s, size in zip(SPLITS, allocate(len(group), ratios)):
                result[s].extend(group[offset:offset + size])
                offset += size
    for values in result.values():
        values.sort(key=lambda r: r['video_path'])
    verify_splits(result)
    return result


def verify_splits(splits):
    flat = [r for rows in splits.values() for r in rows]
    if any(audit(flat).values()):
        raise ValueError('Duplicate video path, filename or content in split manifests')
    for a in SPLITS:
        for b in SPLITS:
            if a >= b:
                continue
            for key in ('subject_id', 'pair_id', 'group_id'):
                left = {r.get(key) for r in splits[a]} - {None, ''}
                right = {r.get(key) for r in splits[b]} - {None, ''}
                if left & right:
                    raise ValueError(f'{key} leakage between splits')
    return {'status': 'PASS' if flat else 'NOT_VALIDATED',
            'counts': {s: dict(Counter(r['class'] for r in rows)) for s, rows in splits.items()},
            'cache_policy': 'No frame extraction cache; sequences decoded from source videos on demand.'}


def verify_sources(rows):
    for row in rows:
        path = Path(row['video_path'])
        if str(path.resolve()) != row['video_path'] or not path.is_file() or sha256(path) != row['sha256']:
            raise ValueError(f'Source missing/changed since inspection: {path}; rerun inspect_dataset.py')


def assign_pairs(rows, config):
    pattern = config['data'].get('pair_regex')
    if pattern:
        for row in rows:
            match = re.search(pattern, row['filename'])
            if not match:
                raise ValueError(f"Pair pattern did not match {row['filename']}")
            row['pair_id'] = match.group('pair')
    return rows


def prepare_records(rows, config):
    """Deduplicate manifests only, preserving all pair/subject links via components."""
    rows = [dict(r) for r in rows]
    assign_pairs(rows, config)
    if duplicate_groups(rows, 'video_path') or duplicate_groups(rows, 'filename'):
        raise ValueError('Duplicate path/filename requires review')
    parents = {r['video_path']: r['video_path'] for r in rows}
    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x
    def union(a, b):
        a, b = sorted((find(a), find(b)))
        parents[b] = a
    for key in ('sha256', 'subject_id', 'pair_id'):
        seen = {}
        for row in rows:
            value = row.get(key)
            if not value:
                continue
            if value in seen:
                union(row['video_path'], seen[value])
            else:
                seen[value] = row['video_path']
    unique, excluded = {}, []
    for row in sorted(rows, key=lambda r: r['video_path']):
        row['group_id'] = find(row['video_path'])
        previous = unique.get(row['sha256'])
        if previous:
            if previous['class'] != row['class']:
                raise ValueError('Identical content has conflicting class labels')
            excluded.append({'video_path': row['video_path'], 'canonical_path': previous['video_path'],
                             'sha256': row['sha256'], 'reason': 'exact_content_duplicate'})
        else:
            unique[row['sha256']] = row
    return list(unique.values()), excluded
