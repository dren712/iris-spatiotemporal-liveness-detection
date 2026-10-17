from pathlib import Path
import sys
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config import load_config


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/config.yaml')
    parser.add_argument('--output-root', type=Path, default=ROOT,
                        help='Separate artifact root, useful for synthetic fixtures')
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    return args, load_config(args.config)
