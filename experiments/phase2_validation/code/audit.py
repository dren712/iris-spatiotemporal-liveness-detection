"""Read-only source audit and metadata-only split locking; no model or identity inspection."""
import csv,re,itertools,random,collections
import numpy as np
import cv2
from common import *
from src.utils.config import load_config
from src.data.split_dataset import prepare_records,verify_splits
from src.data.video_reader import inspect_video,read_sequence


def components(rows,links):
 parent={r['video_path']:r['video_path'] for r in rows}
 def find(a):
  while parent[a]!=a:
   parent[a]=parent[parent[a]];a=parent[a]
  return a
 def union(a,b):
  a,b=sorted((find(a),find(b)));parent[b]=a
 for a,b in links:union(a,b)
 for r in rows:r['group_id']=find(r['video_path'])
 return rows


def balanced_partition(rows,ratios,seed,min_groups=2):
 groups=collections.defaultdict(list)
 for r in rows:groups[r['group_id']].append(r)
 keys=sorted(groups);random.Random(seed).shuffle(keys)
 if len(keys)<3*min_groups:raise ValueError('Insufficient independent groups; no silently relaxed split')
 counts=np.array([[sum(int(r['label'])==c for r in groups[k]) for c in (0,1)] for k in keys])
 targets=np.array(ratios)[:,None]*counts.sum(0)
 best=None;score=float('inf')
 if len(keys)>12:raise ValueError('Exhaustive allocation would be too large; protocol review needed before training')
 for assignment in itertools.product(range(3),repeat=len(keys)):
  if min(collections.Counter(assignment).get(s,0) for s in range(3))<min_groups:continue
  totals=np.array([counts[np.array(assignment)==s].sum(0) for s in range(3)])
  if not (totals>0).all():continue
  value=float((((totals-targets)/targets)**2).sum())
  if value<score-1e-12:best=assignment;score=value
 if best is None:raise ValueError('No feasible balanced partition')
 return {s:sorted([r for k,a in zip(keys,best) if a==i for r in groups[k]],key=lambda r:r['video_path']) for i,s in enumerate(['train','val','test'])}


def resize_rgb(frame):
 return cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),(224,224),interpolation=cv2.INTER_AREA)


def fingerprint(rgb):
 gray=np.stack([cv2.resize(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),(32,32),interpolation=cv2.INTER_AREA) for x in rgb]).astype(np.float32)/255
 h=[]
 for f in gray:
  coef=cv2.dct(f)[:8,:8].flatten()[1:];h.append(coef>np.median(coef))
 return gray,np.array(h)


def screen_pair(a,b,cfg):
 ga,ha=a;gb,hb=b
 for offset in cfg['offsets']:
  aa=slice(max(0,offset),min(16,16+offset));bb=slice(max(0,-offset),min(16,16-offset))
  ham=np.count_nonzero(ha[aa]!=hb[bb],axis=1)
  if len(ham)<cfg['minimum_overlap']:continue
  if ham.mean()<=cfg['phash_mean_max'] and ham.max()<=cfg['phash_frame_max']:
   mae=float(np.abs(ga[aa]-gb[bb]).mean())
   if mae<=cfg['grayscale_mae_max']:return {'offset':offset,'mean_hamming':float(ham.mean()),'mae':mae}
 return None


def main():
 cv2.setNumThreads(1);cfg=protocol()
 if (EXP/'private/split_lock.json').exists():raise RuntimeError('Split already locked')
 # Snapshot old artifacts, source and paper before any new experiment.
 paths=set(read(ROOT/'outputs/phase5/protected_files_before.json'))
 for folder in ['src','scripts','tests','configs','paper','outputs','data/splits']:
  paths.update(str(p.resolve()) for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'matplotlib_cache' not in p.parts)
 paths.update(str(p.resolve()) for p in ROOT.glob('PHASE*.md'))
 write(EXP/'private/historical_snapshot.json',{p:digest(p) for p in sorted(paths)})
 old=list(csv.DictReader((ROOT/'outputs/dataset_inventory.csv').open()))
 actual=sorted(p.resolve() for d in ['real','fake'] for p in (ROOT/f'data/raw/{d}').iterdir() if p.suffix.lower()=='.mp4')
 assert set(map(str,actual))=={r['video_path'] for r in old}
 rows=[]
 for i,r in enumerate(old):
  fresh=inspect_video(r['video_path'])
  assert fresh['sha256']==r['sha256'] and fresh['readable'] and not fresh['issue']
  rows.append({**r,**fresh})
  if (i+1)%30==0:print(f'Readability/hash audit {i+1}/{len(old)}',flush=True)
 write(EXP/'private/inventory.json',rows)
 unique,excluded=prepare_records(rows,load_config());unique.sort(key=lambda r:r['video_path'])
 old_membership={r['video_path']:s for s in ['train','val','test'] for r in csv.DictReader((ROOT/f'data/splits/{s}.csv').open())}
 oldsplit={s:[r for r in unique if old_membership[r['video_path']]==s] for s in ['train','val','test']};verify_splits(oldsplit)
 links=[];seen={};date_splits=collections.defaultdict(set)
 for r in unique:
  for key in [('existing',r['group_id'])]+([('replay_date',re.search(r'20\d{6}',r['filename']).group())] if r['class']=='replay' else []):
   if key in seen:links.append((r['video_path'],seen[key]))
   else:seen[key]=r['video_path']
  r['capture_date']=re.search(r'20\d{6}',r['filename']).group()
  date_splits[(r['class'],r['capture_date'])].add(old_membership[r['video_path']])
 descriptors=[]
 for i,r in enumerate(unique):
  pixels=np.stack(read_sequence(r['video_path'],16,resize_rgb))
  # Cache is private, input-only. It is used for audit now; test tensors enter no model until lock.
  np.save(EXP/f'private/pixels_{i:03d}.npy',pixels)
  r['cache_index']=i
  descriptors.append(fingerprint(pixels))
  if (i+1)%30==0:print(f'Content-only duplicate screen decoded {i+1}/{len(unique)}',flush=True)
 candidates=[];nearest=[];border=[]
 mask=np.ones((32,32),bool);mask[8:24,8:24]=False
 for i,r in enumerate(unique):
  values=[]
  for j in range(i+1,len(unique)):
   match=screen_pair(descriptors[i],descriptors[j],cfg['near_duplicate_screen'])
   if match:
    candidates.append({'a':i,'b':j,'cross_old_split':old_membership[r['video_path']]!=old_membership[unique[j]['video_path']],**match})
    links.append((r['video_path'],unique[j]['video_path']))
  for j in range(len(unique)):
   if i==j:continue
   values.append(float(np.count_nonzero(descriptors[i][1]!=descriptors[j][1],axis=1).mean()))
   if old_membership[r['video_path']]!=old_membership[unique[j]['video_path']]:
    border.append(float(np.abs(descriptors[i][0][:,mask]-descriptors[j][0][:,mask]).mean()))
  nearest.append(min(values))
 components(unique,links)
 splits=balanced_partition(unique,cfg['split_targets'],cfg['split_seed'],cfg['minimum_groups_per_partition']);verify_splits(splits)
 assert {r['video_path'] for a in splits.values() for r in a}=={r['video_path'] for r in unique}
 assert {r['video_path'] for r in balanced_partition(list(reversed(unique)),cfg['split_targets'],cfg['split_seed'],2)['test']}=={r['video_path'] for r in splits['test']}
 for a,b in itertools.combinations(splits,2):
  assert not {r['capture_date'] for r in splits[a] if r['class']=='replay'} & {r['capture_date'] for r in splits[b] if r['class']=='replay'}
 write(EXP/'private/splits.json',splits);write(EXP/'private/near_duplicate_candidates.json',candidates)
 summary={'raw':len(rows),'raw_classes':dict(collections.Counter(r['class'] for r in rows)),
 'unique':len(unique),'unique_classes':dict(collections.Counter(r['class'] for r in unique)),
 'excluded_exact_copies':len(excluded),'unreadable':0,'exact_hash_old_split_isolation':'PASS',
 'capture_date_counts':{c:len({r['capture_date'] for r in unique if r['class']==c}) for c in ['real','replay']},
 'old_date_groups_crossing_splits':{c:sum(len(v)>1 for (cc,d),v in date_splits.items() if cc==c) for c in ['real','replay']},
 'strict_near_duplicate_candidates':len(candidates),'candidates_cross_old_split':sum(c['cross_old_split'] for c in candidates),
 'nearest_phash_mean_hamming_quantiles':np.quantile(nearest,[0,.25,.5,.75,1]).tolist(),
 'cross_split_outer_frame_mae_quantiles':np.quantile(border,[0,.25,.5,.75,1]).tolist(),
 'new_groups':len({r['group_id'] for r in unique}),
 'splits':{s:{'n':len(v),'real':sum(r['class']=='real' for r in v),'replay':sum(r['class']=='replay' for r in v),'groups':len({r['group_id'] for r in v}),'replay_dates':len({r['capture_date'] for r in v if r['class']=='replay'})} for s,v in splits.items()},
 'historical_partition_overlap':{s:dict(collections.Counter(old_membership[r['video_path']] for r in v)) for s,v in splits.items()},
 'subject_independence':'UNKNOWN','devices':'UNKNOWN','replay_date_disjoint':True,
 'all_class_date_disjoint':False,'snapshot_files':len(paths)}
 write(EXP/'metrics/split_audit.json',summary)
 write(EXP/'private/split_lock.json',{'protocol_sha256':digest(EXP/'configs/protocol.json'),'splits_sha256':digest(EXP/'private/splits.json'),'inventory_sha256':digest(EXP/'private/inventory.json')})
 print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
