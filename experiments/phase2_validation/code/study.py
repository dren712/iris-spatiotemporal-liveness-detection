"""Frozen-protocol paired-seed ablation, with one test pass for each locked checkpoint."""
import argparse,copy,csv,json,os,time,platform,random
from datetime import datetime,timezone
import numpy as np
import torch,torchvision
from torch.utils.data import Dataset,DataLoader
from common import *
from models import build
from src.training.data import SequenceTransform
from src.training.core import seed_everything,train_epoch,evaluate,save_checkpoint,load_checkpoint
from src.evaluation.final_analysis import wilson_interval

KINDS=['A_mean','B_lstm']
class Pixels(Dataset):
 def __init__(self,rows,seed=42,epoch=0,training=False):
  self.rows=rows;self.seed=seed;self.epoch=epoch;self.training=training
  self.transform=SequenceTransform(training,**protocol()['augmentation'])
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];pixels=torch.from_numpy(np.load(EXP/f"private/pixels_{r['cache_index']:03d}.npy"))
  pixels=pixels.permute(0,3,1,2)
  # Per-example RNG makes augmentation exactly paired across architectures,
  # independent of their different head/dropout RNG consumption.
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(self.seed*1_000_003+self.epoch*1009+r['cache_index'])
   x=self.transform(pixels)
  return {'frames':x,'label':int(r['label']),'video_path':r['video_path']}

def loader(rows,seed=42,epoch=0,training=False):
 return DataLoader(Pixels(rows,seed,epoch,training),batch_size=protocol()['batch_size'],num_workers=0,
   shuffle=training,generator=torch.Generator().manual_seed(seed+epoch))

def verify_lock():
 lock=read(EXP/'private/split_lock.json')
 for name,key in [('configs/protocol.json','protocol_sha256'),('private/splits.json','splits_sha256'),('private/inventory.json','inventory_sha256')]:
  assert digest(EXP/name)==lock[key],f'Changed locked input {name}'
 for r in read(EXP/'private/inventory.json'):assert digest(r['video_path'])==r['sha256'],'Source bytes changed'
 return lock

def get_device():
 if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':raise RuntimeError('Implicit fallback forbidden')
 return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def fit():
 if (EXP/'private/selection_lock.json').exists():raise RuntimeError('All checkpoints already locked; retraining prohibited')
 cfg=protocol();verify_lock();splits=read(EXP/'private/splits.json');device=get_device()
 code_hashes={p.name:digest(p) for p in [EXP/f'code/{n}.py' for n in ['models','study','common','audit']]}
 lockpath=EXP/'private/training_protocol_lock.json'
 if lockpath.exists():assert read(lockpath)=={'code':code_hashes,'protocol':digest(EXP/'configs/protocol.json')}
 else:write(lockpath,{'code':code_hashes,'protocol':digest(EXP/'configs/protocol.json')})
 write(EXP/'metrics/environment.json',{'device':str(device),'python':sys.version.split()[0],'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'platform':platform.platform(),'threads':4,'seed_policy':'paired augmentation and sample order; deterministic algorithms warn_only; MPS exact bitwise replay not guaranteed'})
 results=[]
 for seed in cfg['training_seeds']:
  for kind in KINDS:
   name=f'{kind}_seed{seed}';resultfile=EXP/f'metrics/{name}_validation.json';ckpt=EXP/f'checkpoints/{name}.pt'
   if resultfile.exists():
    result=read(resultfile);assert digest(ckpt)==result['checkpoint_sha256'];results.append(result);continue
   seed_everything(seed);model=build(kind,True).to(device)
   optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
   seed_everything(seed)
   best=float('inf');stale=0;history=[]
   for epoch in range(1,cfg['max_epochs']+1):
    started=time.perf_counter()
    tr=train_epoch(model,loader(splits['train'],seed,epoch,True),optimizer,device)
    val,_=evaluate(model,loader(splits['val']),device)
    history.append({'epoch':epoch,'training_loss':tr['loss'],'training_accuracy':tr['accuracy'],'validation_loss':val['loss'],'validation_accuracy':val['accuracy'],'seconds':time.perf_counter()-started})
    if val['loss']<best-cfg['min_delta']:
     best=val['loss'];stale=0
     save_checkpoint(ckpt,model,{'model_kind':kind,'seed':seed,'epoch':epoch,'validation_metrics':val,'protocol':cfg,'protocol_sha256':digest(EXP/'configs/protocol.json'),'split_sha256':digest(EXP/'private/splits.json')})
    else:stale+=1
    write(EXP/f'metrics/{name}_history.json',history)
    print(json.dumps({'run':name,**history[-1],'stale':stale}),flush=True)
    if stale>=cfg['patience']:break
   bestpayload=load_checkpoint(ckpt,model)
   # Validation prediction readout from the selected checkpoint only.
   val,rows=evaluate(model,loader(splits['val']),device)
   assert abs(val['loss']-bestpayload['validation_metrics']['loss'])<1e-5
   write(EXP/f'private/{name}_validation_predictions.json',rows)
   result={'model':kind,'seed':seed,'best_epoch':bestpayload['epoch'],'epochs_run':len(history),'validation':val,'validation_accuracy_ci95':wilson_interval(val['tn']+val['tp'],val['n']),
    'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'checkpoint_bytes':ckpt.stat().st_size,'checkpoint_sha256':digest(ckpt)}
   write(resultfile,result);results.append(result)
   del optimizer,model
   if device.type=='mps':torch.mps.empty_cache()
 verify_lock()
 write(EXP/'private/selection_lock.json',{'locked_at':datetime.now(timezone.utc).isoformat(),'device':str(device),'protocol_sha256':digest(EXP/'configs/protocol.json'),'split_sha256':digest(EXP/'private/splits.json'),'checkpoints':{f"{r['model']}_seed{r['seed']}":r['checkpoint_sha256'] for r in results},'selection':'All six runs retained; minimum validation loss within run; no seed/model ranking used to discard runs'})
 write(EXP/'metrics/validation_results.json',results)
 print('All six validation-selected checkpoints locked; test has not been evaluated.',flush=True)

def test():
 verify_lock();cfg=protocol();lock=read(EXP/'private/selection_lock.json');device=torch.device(lock['device'])
 assert lock['protocol_sha256']==digest(EXP/'configs/protocol.json') and lock['split_sha256']==digest(EXP/'private/splits.json')
 for name,h in lock['checkpoints'].items():assert digest(EXP/f'checkpoints/{name}.pt')==h
 started=EXP/'private/test_started.json'
 with started.open('x') as f:json.dump({'started_at':datetime.now(timezone.utc).isoformat(),'policy':'Exactly one readout per locked run; all three seeds retained'},f)
 splits=read(EXP/'private/splits.json');results=read(EXP/'metrics/validation_results.json')
 for result in results:
  kind,seed=result['model'],result['seed'];name=f'{kind}_seed{seed}'
  seed_everything(seed);model=build(kind,False).to(device);load_checkpoint(EXP/f'checkpoints/{name}.pt',model)
  metrics,rows=evaluate(model,loader(splits['test']),device)
  result['test']=metrics;result['test_accuracy_ci95']=wilson_interval(metrics['tn']+metrics['tp'],metrics['n'])
  write(EXP/f'private/{name}_test_predictions.json',rows)
  write(EXP/f'metrics/{name}_test.json',result)
  print(json.dumps({'run':name,'test':metrics,'wilson':result['test_accuracy_ci95']}),flush=True)
  del model
  if device.type=='mps':torch.mps.empty_cache()
 write(EXP/'metrics/results.json',results)
 fields=['model','seed','split','n','accuracy','precision','recall','f1','specificity','apcer','bpcer','acer','tn','fp','fn','tp','wilson_lower','wilson_upper','best_epoch','epochs_run','parameters','trainable_parameters','checkpoint_bytes']
 with (EXP/'metrics/results.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for r in results:
   for split in ['validation','test']:
    row={k:r[k] for k in ['model','seed','best_epoch','epochs_run','parameters','trainable_parameters','checkpoint_bytes']}
    row.update({k:r[split][k] for k in ['n','accuracy','precision','recall','f1','specificity','apcer','bpcer','acer','tn','fp','fn','tp']})
    row.update(split=split,wilson_lower=r[f'{split}_accuracy_ci95'][0],wilson_upper=r[f'{split}_accuracy_ci95'][1]);writer.writerow(row)
 write(EXP/'private/test_completed.json',{'completed_at':datetime.now(timezone.utc).isoformat(),'checkpoint_evaluations':len(results),'passes_per_checkpoint':1})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['fit','test']);args=p.parse_args()
 torch.set_num_threads(4);torch.hub.set_dir(str(ROOT/'outputs/torch_cache'))
 fit() if args.action=='fit' else test()
