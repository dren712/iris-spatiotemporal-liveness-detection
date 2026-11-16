"""Same locked seed-42 timing protocol for both models; no test examples or metric selection."""
import time,platform,subprocess,copy,os
import cv2,numpy as np,torch
from common import *
from models import build
from study import Pixels
from src.data.video_reader import read_sequence
from src.data.preprocessing import FramePreprocessor
from src.training.core import load_checkpoint

def sync(device):
 if device.type=='mps':torch.mps.synchronize()
def stats(x):
 a=np.asarray(x);return {'n':len(a),'mean_ms':float(a.mean()*1000),'median_ms':float(np.median(a)*1000),'sd_ms':float(a.std(ddof=1)*1000),'min_ms':float(a.min()*1000),'max_ms':float(a.max()*1000),'videos_per_second':float(1/a.mean())}
def main():
 cfg=protocol();assert (EXP/'private/test_completed.json').exists()
 if (EXP/'metrics/benchmarks.json').exists():raise RuntimeError('Benchmarks already recorded; no fastest-run selection')
 torch.set_num_threads(4);cv2.setNumThreads(1)
 if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':raise RuntimeError('Implicit fallback forbidden')
 rows=read(EXP/'private/splits.json')['train'];selected=[]
 for label in [0,1]:
  group=sorted([r for r in rows if int(r['label'])==label],key=lambda r:float(r['duration']))
  selected.extend(group[int(q*(len(group)-1))] for q in [.2,.5,.8])
 lock=read(EXP/'private/selection_lock.json');out=[]
 for device in [torch.device('cpu')]+([torch.device('mps')] if torch.backends.mps.is_available() else []):
  for kind in ['A_mean','B_lstm']:
   name=f"{kind}_seed{cfg['benchmark_seed']}";ckpt=EXP/f'checkpoints/{name}.pt';assert digest(ckpt)==lock['checkpoints'][name]
   model=build(kind,False).eval().to(device);load_checkpoint(ckpt,model)
   x=Pixels(selected)[0]['frames'].unsqueeze(0).to(device);timings=[];e2e=[]
   with torch.inference_mode():
    for _ in range(cfg['benchmark_warmups']):model(x)
    sync(device)
    for _ in range(cfg['benchmark_runs']):
     sync(device);start=time.perf_counter();logits=model(x);sync(device);timings.append(time.perf_counter()-start)
    assert logits.shape==(1,2) and torch.isfinite(logits).all()
    for rep in range(cfg['benchmark_e2e_repetitions']):
     for i,r in enumerate(selected):
      sync(device);start=time.perf_counter()
      frames=torch.stack(read_sequence(r['video_path'],16,FramePreprocessor(224,'whole'))).unsqueeze(0)
      decoded=time.perf_counter();frames=frames.to(device);sync(device);transferred=time.perf_counter()
      logits=model(frames);sync(device);inferred=time.perf_counter()
      pred=int(logits.softmax(1).argmax(1).cpu().item());sync(device);end=time.perf_counter()
      assert pred in (0,1) and torch.isfinite(logits).all()
      e2e.append({'anonymous_index':i,'class_label':int(r['label']),'repetition':rep,'decode':decoded-start,'transfer':transferred-decoded,'inference':inferred-transferred,'decision':end-inferred,'total':end-start})
   result={'model':kind,'device':str(device),'seed':cfg['benchmark_seed'],'model_only':stats(timings),'model_only_seconds':timings,'e2e':{k:stats([r[k] for r in e2e]) for k in ['decode','transfer','inference','decision','total']},'e2e_runs':e2e,'dtype':'float32','batch':1,'input_shape':[1,16,3,224,224],'warmups':cfg['benchmark_warmups'],'threads':4,'opencv_threads':1}
   write(EXP/f'metrics/benchmark_{kind}_{device}.json',result);out.append(result)
   print(json.dumps({'model':kind,'device':str(device),'model_only':result['model_only'],'e2e':result['e2e']['total']}),flush=True)
   assert digest(ckpt)==lock['checkpoints'][name]
   del model
   if device.type=='mps':torch.mps.empty_cache()
 try:
  hardware=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
  ram=int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True).strip())
 except (OSError,subprocess.CalledProcessError,ValueError):hardware=platform.machine();ram=None
 write(EXP/'metrics/benchmarks.json',{'hardware':hardware,'ram_bytes':ram,'platform':platform.platform(),'torch':str(torch.__version__),'opencv':cv2.__version__,'runs':out,'protocol':'Seed42 chosen before scores; same six training videos; native two-pass decoder, no processed cache for e2e; warm process; OS cache not flushed; acquisition and model loading excluded; sequential with no other model jobs'})
if __name__=='__main__':main()
