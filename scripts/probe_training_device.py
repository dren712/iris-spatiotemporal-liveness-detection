"""Check native MPS on synthetic data before any experiment; no optimizer update."""
import json
import os
import platform
import time
import torch
from _common import ROOT
from src.models.mobilenet_v3_lstm import MobileNetV3LSTM
from src.training.core import configure_stage


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    result={'mps_available':torch.backends.mps.is_available(),'fallback_env':os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK'),
            'platform':platform.platform()}
    if result['fallback_env']=='1':raise RuntimeError('Disable implicit MPS fallback')
    if result['mps_available']:
        try:
            model=MobileNetV3LSTM(pretrained=False).to('mps')
            configure_stage(model,'B',11)
            model.train();model.backbone.eval()
            x=torch.randn(4,16,3,224,224,device='mps')
            labels=torch.tensor([0,1,0,1],device='mps')
            start=time.perf_counter()
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                loss=torch.nn.functional.cross_entropy(model(x),labels)
                loss.backward()
                if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise RuntimeError('Nonfinite MPS output/gradients')
            torch.mps.synchronize()
            result.update(stable=True,seconds=time.perf_counter()-start)
        except RuntimeError as exc:
            result.update(stable=False,error=str(exc))
    else:result['stable']=False
    out=ROOT/'outputs/phase4';out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():raise RuntimeError('Run is locked; probe record will not be overwritten')
    (out/'device_probe.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
