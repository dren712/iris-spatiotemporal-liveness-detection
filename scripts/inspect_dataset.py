"""Scan every recognized video completely; never infer counts from archive names."""
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from _common import ROOT, arguments
from src.data.video_reader import VIDEO_EXTENSIONS, inspect_video
from src.data.split_dataset import audit

FIELDS = ['video_path', 'filename', 'class', 'label', 'extension', 'duration', 'fps', 'width', 'height',
          'total_frames', 'readable_frames', 'readable', 'issue', 'sha256', 'subject_id']


def discover(roots):
    seen = set()
    for root in roots:
        if not root.is_dir():
            raise ValueError(f'Discovery directory does not exist: {root}')
        for directory, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in {'.git', '.venv', 'node_modules', '__pycache__'})
            for name in sorted(files):
                path = (Path(directory) / name).resolve()
                if path.suffix.lower() in VIDEO_EXTENSIONS and path not in seen:
                    seen.add(path)
                    yield path


def classify(path):
    aliases = {'real': 'real', 'live': 'real', 'fake': 'replay', 'replay': 'replay'}
    classes = {aliases[p.lower()] for p in path.parts[:-1] if p.lower() in aliases}
    return classes.pop() if len(classes) == 1 else 'unknown'


def main():
    args, config = arguments(__doc__)
    roots = [(ROOT / p).resolve() for p in config['data']['discovery_roots']]
    out = args.output_root / 'outputs'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    pattern = config['data'].get('subject_regex')
    for path in discover(roots):
        row = inspect_video(path)
        cls = classify(path)
        row.update({'class': cls, 'label': config['labels'].get(cls, ''), 'subject_id': ''})
        if pattern:
            match = re.search(pattern, path.name)
            if match:
                row['subject_id'] = match.group('subject')
            else:
                row['issue'] = ';'.join(filter(None, [row['issue'], 'subject_id_unmatched']))
        if cls == 'unknown':
            row['issue'] = ';'.join(filter(None, [row['issue'], 'unknown_class']))
        rows.append(row)
        print(f"{len(rows)}: {path.name}: {row['readable_frames']} frames, {row['issue'] or 'OK'}", flush=True)
    with (out / 'dataset_inventory.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    def stats(key):
        values = [float(r[key]) for r in rows if r[key] != '' and float(r[key]) > 0]
        return dict(min=min(values), max=max(values), average=sum(values)/len(values)) if values else None
    counts = Counter(r['class'] for r in rows)
    summary = {'discovery_roots': list(map(str, roots)), 'total_videos': len(rows),
               'class_counts': {c: counts[c] for c in ('real', 'replay', 'unknown')},
               'class_balance': {c: counts[c]/len(rows) if rows else None for c in ('real', 'replay')},
               'duration_seconds': stats('duration'), 'fps': stats('fps'),
               'resolutions': dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
               'unreadable': [r['video_path'] for r in rows if not r['readable']],
               'flagged': [r for r in rows if r['issue']], 'duplicates': audit(rows),
               'subject_status': 'Configured filename regex' if pattern else 'Unavailable: no verified video subject convention configured',
               'status': 'SCANNED' if rows else 'NO_VIDEO_DATASET',
               'decode_limit': 'Sequential decoding to first failure/EOF; frame-count mismatch flagged. OpenCV cannot prove absence of every corruption.'}
    (out / 'dataset_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if rows else 2


if __name__ == '__main__':
    raise SystemExit(main())
