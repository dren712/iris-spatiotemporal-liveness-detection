"""Fail closed on private material or common credential patterns in Git's candidate/index blobs."""
import argparse
import re
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CHARTS={'final_test_confusion_matrix.png','validation_confusion_matrix_final.png',
        'latency_comparison.png','prediction_confidence.png','loss_curves.png','accuracy_curves.png'}
EXPERIMENT_FILES = {
    'experiments/phase2_validation/README.md',
    'experiments/phase2_validation/code/audit.py',
    'experiments/phase2_validation/code/benchmark.py',
    'experiments/phase2_validation/code/common.py',
    'experiments/phase2_validation/code/models.py',
    'experiments/phase2_validation/code/report.py',
    'experiments/phase2_validation/code/study.py',
    'experiments/phase2_validation/configs/protocol.json',
    'experiments/phase2_validation/figures/accuracy_f1_comparison.png',
    'experiments/phase2_validation/figures/cnn_lstm_confusion_matrix.png',
    'experiments/phase2_validation/figures/cnn_only_confusion_matrix.png',
    'experiments/phase2_validation/figures/latency_comparison.png',
    'experiments/phase2_validation/figures/pad_error_comparison.png',
    'experiments/phase2_validation/figures/parameter_count_comparison.png',
    'experiments/phase2_validation/figures/validation_learning_curves.png',
    'experiments/phase2_validation/metrics/A_mean_seed123_history.json',
    'experiments/phase2_validation/metrics/A_mean_seed2026_history.json',
    'experiments/phase2_validation/metrics/A_mean_seed42_history.json',
    'experiments/phase2_validation/metrics/B_lstm_seed123_history.json',
    'experiments/phase2_validation/metrics/B_lstm_seed2026_history.json',
    'experiments/phase2_validation/metrics/B_lstm_seed42_history.json',
    'experiments/phase2_validation/metrics/aggregate_results.csv',
    'experiments/phase2_validation/metrics/aggregate_results.json',
    'experiments/phase2_validation/metrics/benchmarks.json',
    'experiments/phase2_validation/metrics/decision.json',
    'experiments/phase2_validation/metrics/environment.json',
    'experiments/phase2_validation/metrics/external_literature.csv',
    'experiments/phase2_validation/metrics/external_literature.json',
    'experiments/phase2_validation/metrics/results.csv',
    'experiments/phase2_validation/metrics/results.json',
    'experiments/phase2_validation/metrics/split_audit.json',
    'experiments/phase2_validation/reports/ablation_results.md',
    'experiments/phase2_validation/reports/experiment_protocol.md',
    'experiments/phase2_validation/reports/external_literature.md',
    'experiments/phase2_validation/reports/final_phase2_report.md',
    'experiments/phase2_validation/reports/initial_project_audit.md',
    'experiments/phase2_validation/reports/local_comparison_table.md',
    'experiments/phase2_validation/reports/model_complexity.md',
    'experiments/phase2_validation/reports/split_audit.md',
    'experiments/phase2_validation/tests/test_validation_study.py',
}
TABLES={'final_classification_results','computational_performance','model_complexity','baseline_comparison',
        'confidence_intervals','prediction_confidence_summary','published_reported_metrics'}
DENIED={'.mp4','.avi','.mov','.mkv','.webm','.m4v','.rar','.zip','.7z','.tar','.gz',
        '.pt','.pth','.onnx','.tflite','.npy','.npz','.pem','.key','.p12','.pfx'}
PATTERNS={
    'private key':rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----',
    'GitHub credential':rb'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b',
    'AWS credential':rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b',
    'API credential':rb'\bsk-(?:proj-)?[A-Za-z0-9_-]{30,}\b',
    'credential URL':rb'https?://[^\s/:]+:[^\s/@]+@',
    'local home path':b'/'+b'Users/'+rb'[^\s]+|'+b'/'+b'home/'+rb'[^\s]+',
    'private recording identifier':rb'D\d+_(?:Real|Fake)_(?:PXL_)?20\d{6}',
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged',action='store_true',help='Read actual staged blobs, not working-tree contents')
    args=parser.parse_args()
    command=['git','ls-files','-z','--cached']
    if not args.staged:command+=['--others','--exclude-standard']
    paths=sorted(set(subprocess.check_output(command,cwd=ROOT).decode().split('\0'))-{''})
    if not paths:raise SystemExit('No release files to audit')
    errors=[];total=0
    for name in paths:
        p=Path(name);suffix=p.suffix.lower()
        data=(subprocess.check_output(['git','show',':'+name],cwd=ROOT) if args.staged else (ROOT/p).read_bytes())
        total+=len(data)
        if (ROOT/p).is_symlink():errors.append((name,'symlink'))
        if suffix in DENIED or p.name.startswith('.env'):errors.append((name,'private/credential extension'))
        if any(part in {'.venv','venv','__pycache__','.pytest_cache','.git','node_modules'} for part in p.parts):errors.append((name,'generated/dependency directory'))
        if name.startswith('data/') and name!='data/README.md':errors.append((name,'private data directory'))
        image=suffix in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}
        if image and not((name.startswith('outputs/plots/') and p.name in CHARTS) or name in EXPERIMENT_FILES):errors.append((name,'unreviewed imagery'))
        if name.startswith('experiments/') and name not in EXPERIMENT_FILES and name != 'experiments/phase2_validation/PUBLICATION_AUDIT.md':errors.append((name,'unreviewed experiment artifact'))
        if name.startswith('outputs/'):
            approved=name in {'outputs/README.md','outputs/results_summary.json','outputs/experiment_results.csv'}
            approved|=p.parent==Path('outputs/plots') and p.name in CHARTS
            approved|=p.parent==Path('outputs/tables') and p.stem in TABLES and suffix in {'.csv','.md','.tex'}
            if not approved:errors.append((name,'unreviewed generated artifact'))
        if len(data)>5_000_000:errors.append((name,'unnecessary large file'))
        if not image:
            for kind,pattern in PATTERNS.items():
                if re.search(pattern,data):errors.append((name,kind))
    if errors:
        for name,kind in errors:print(f'FAIL: {name}: {kind}')
        raise SystemExit(1)
    print(f'PASS: {len(paths)} files, {total:,} bytes; private-file and common credential checks clean.')
    print('Heuristic scan plus explicit artifact allowlist; not a guarantee against every possible secret.')


if __name__=='__main__':main()
