import csv
import json
from _common import arguments
from src.data.split_dataset import make_splits, verify_splits, verify_sources, audit, SPLITS, prepare_records


def main():
    args, cfg = arguments('Create stratified video-level splits from a verified inventory')
    folder = args.output_root / 'data/splits'
    folder.mkdir(parents=True, exist_ok=True)
    out = args.output_root / 'outputs'
    out.mkdir(parents=True, exist_ok=True)
    # Invalidate previous success artifacts before checking the new inventory.
    for name in ('dataloader_validation.json', 'split_validation.json'):
        (out / name).unlink(missing_ok=True)
    for name in ('real_sequence_sample.png', 'fake_sequence_sample.png'):
        (out / 'plots' / name).unlink(missing_ok=True)
    splits = {s: [] for s in SPLITS}
    error = None
    rows = []
    duplicates = []
    try:
        with (out / 'dataset_inventory.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        verify_sources(rows)
        candidates = [r for r in rows if r['readable'] == 'True' and not r['issue']]
        eligible, duplicates = prepare_records(candidates, cfg)
        d = cfg['data']
        splits = make_splits(eligible, [d[f'{s}_ratio'] for s in SPLITS], d['random_seed'])
    except (ValueError, OSError) as exc:
        error = str(exc)
    for name, records in splits.items():
        with (folder / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['video_path', 'class', 'label'], extrasaction='ignore')
            writer.writeheader()
            writer.writerows(records)
    result = verify_splits(splits)
    result.update(error=error, duplicate_exclusions=duplicates, excluded_videos=[r['video_path'] for r in rows if r['readable'] != 'True' or r['issue']],
                  seed=cfg['data']['random_seed'], subject_independent=bool(cfg['data'].get('subject_regex')),
                  pair_grouped=bool(cfg['data'].get('pair_regex')))
    if error:
        result['status'] = 'NOT_VALIDATED'
    (out / 'split_groups.json').write_text(json.dumps({s: [{'video_path': r['video_path'], 'group_id': r.get('group_id'), 'pair_id': r.get('pair_id'), 'subject_id': r.get('subject_id')} for r in records] for s, records in splits.items()}, indent=2))
    (out / 'split_validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 2 if error else 0


if __name__ == '__main__':
    raise SystemExit(main())
