"""Locked-model timing only on TRAIN videos; does not compute classification metrics."""
import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torchvision
from _common import ROOT
from src.data.dataset import VideoDataset
from src.models.mobilenet_v3_lstm import build_model

OUT=ROOT/'outputs/phase5'


def sync(device):
    if device.type=='mps':torch.mps.synchronize()


def stats(values):
    a=np.array(values,dtype=float)
    return {'n':len(a),'mean_ms':float(a.mean()*1000),'median_ms':float(np.median(a)*1000),
            'std_sample_ms':float(a.std(ddof=1)*1000),'min_ms':float(a.min()*1000),'max_ms':float(a.max()*1000),
            'videos_per_second':float(1/a.mean()),'equivalent_sampled_frames_per_second':float(16/a.mean())}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',choices=['cpu','mps'],required=True)
    args=p.parse_args();device=torch.device(args.device)
    OUT.mkdir(parents=True,exist_ok=True)
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':raise RuntimeError('Implicit fallback prohibited')
    if device.type=='mps' and not torch.backends.mps.is_available():
        (OUT/'benchmark_mps.json').write_text(json.dumps({'status':'UNAVAILABLE'}));return
    torch.manual_seed(42);torch.set_num_threads(4);cv2.setNumThreads(1)
    lock=json.loads((ROOT/'outputs/phase4/selection_lock.json').read_text())
    path=Path(lock['final_checkpoint'])
    sha=hashlib.sha256(path.read_bytes()).hexdigest();assert sha==lock['checkpoint_sha256']
    payload=torch.load(path,map_location='cpu',weights_only=True)
    config=copy.deepcopy(payload['config']);config['model']['pretrained']=False
    model=build_model(config);model.load_state_dict(payload['state_dict'],strict=True);model.eval().to(device)
    d=config['data']
    ds=VideoDataset(ROOT/'data/splits/train.csv',d['sequence_length'],d['image_size'],d.get('preprocessing','whole'),d.get('center_crop_fraction',1.))
    inventory={r['video_path']:r for r in csv.DictReader((ROOT/'outputs/dataset_inventory.csv').open())}
    # Fixed duration quantiles, independent of labels/prediction difficulty, within each train class.
    indices=[]
    for label in (0,1):
        candidates=sorted([i for i,r in enumerate(ds.rows) if int(r['label'])==label],key=lambda i:float(inventory[ds.rows[i]['video_path']]['duration']))
        indices.extend(candidates[int(q*(len(candidates)-1))] for q in (.2,.5,.8))
    inputs=ds[indices[0]]['frames'].unsqueeze(0).to(device);sync(device)
    assert inputs.shape==(1,16,3,224,224)
    runs=[];end_to_end=[]
    with torch.inference_mode():
        for _ in range(10):
            output=model(inputs)
        sync(device)
        assert torch.isfinite(output).all()
        for i in range(50):
            sync(device);start=time.perf_counter();output=model(inputs);sync(device)
            runs.append(time.perf_counter()-start)
        for repetition in range(3):
            for index in indices:
                sync(device);start=time.perf_counter()
                item=ds[index];frames=item['frames'].unsqueeze(0)
                decoded=time.perf_counter()
                frames=frames.to(device);sync(device);transferred=time.perf_counter()
                logits=model(frames);sync(device);inferred=time.perf_counter()
                decision=int(logits.softmax(1).argmax(1).cpu().item());sync(device);finish=time.perf_counter()
                assert torch.isfinite(logits).all() and decision in (0,1)
                end_to_end.append({'video_path':item['video_path'],'class_label':item['label'],'repetition':repetition+1,
                    'duration_seconds':float(inventory[item['video_path']]['duration']),
                    'decode_preprocess_seconds':decoded-start,'transfer_seconds':transferred-decoded,
                    'inference_seconds':inferred-transferred,'decision_seconds':finish-inferred,'total_seconds':finish-start})
                print(f'{args.device} E2E {len(end_to_end)}/18: {finish-start:.3f}s',flush=True)
    try:
        hardware=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
        ram=int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True).strip())
    except (OSError,subprocess.CalledProcessError,ValueError):hardware=platform.machine();ram=None
    result={'status':'PASS','device':str(device),'checkpoint_sha256':sha,'platform':platform.platform(),
            'hardware':hardware,'system_ram_bytes':ram,'python':sys.version,'torch':str(torch.__version__),
            'torchvision':str(torchvision.__version__),'opencv':cv2.__version__,'torch_threads':4,'opencv_threads':1,
            'warmups':10,'measured_runs':50,'dtype':'float32','batch_shape':[1,16,3,224,224],
            'mode':'eval + inference_mode','input_source':ds.rows[indices[0]]['video_path'],
            'model_only_seconds':runs,'model_only':stats(runs),'e2e_rows':end_to_end,
            'e2e':{k:stats([r[k] for r in end_to_end]) for k in ['decode_preprocess_seconds','transfer_seconds','inference_seconds','decision_seconds','total_seconds']},
            'memory':{'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if sys.platform=='darwin' else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      'scope':'Process lifetime peak including Python, framework, checkpoint load, decode, inputs, inference; not isolated model peak'},
            'protocol':'Six fixed train videos (3/class duration quantiles 20/50/80%), 3 repetitions each; native uncached two-pass Phase 2 decoding. OS file cache not flushed. Devices run sequentially in separate processes. Throughput = reciprocal arithmetic mean latency.'}
    if device.type=='mps':
        result['memory'].update(mps_current_allocated_bytes=torch.mps.current_allocated_memory(),mps_driver_allocated_bytes=torch.mps.driver_allocated_memory(),mps_note='Current allocations after workload, not peak GPU memory')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    (OUT/f'benchmark_{args.device}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'device':args.device,'model_only':result['model_only'],'e2e':result['e2e']['total_seconds']}),flush=True)


if __name__=='__main__':main()
