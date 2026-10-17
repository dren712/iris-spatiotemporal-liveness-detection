"""Architecture counts and safe, weights-free reference comparison."""
from pathlib import Path
import importlib.util
import sys
from unittest.mock import patch
from torchvision import models


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable, 'frozen': total - trainable,
            'parameter_bytes': sum(p.numel() * p.element_size() for p in model.parameters())}


def inspect_baseline(path):
    """Load only the reviewed model definition; do not load checkpoints or MiDaS.

    Weight initialization cannot affect parameter counts. Disable the reference
    constructor's downloads in memory without editing its source or writing pyc.
    """
    original = models.mobilenet_v2
    def unweighted(*args, **kwargs):
        kwargs['weights'] = None
        return original(*args, **kwargs)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec = importlib.util.spec_from_file_location('phase3_reference_fusion', Path(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(models, 'mobilenet_v2', side_effect=unweighted):
            reference = module.FusionMobileNet(num_classes=2)
        return {'status': 'COUNTED', 'source': str(Path(path).resolve()),
                'method': 'Original class instantiated with pretrained downloads disabled in memory; no checkpoint loaded',
                **parameter_counts(reference)}
    except Exception as exc:
        return {'status': 'UNAVAILABLE', 'reason': str(exc)}
    finally:
        sys.dont_write_bytecode = previous
