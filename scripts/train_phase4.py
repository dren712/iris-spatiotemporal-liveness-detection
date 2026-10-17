"""Two controlled experiments, validation-only selection, then separately gated test evaluation."""
import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from pathlib import Path
import torch
import torchvision
from torch.utils.data import DataLoader
from _common import ROOT
from src.utils.config import load_config
from src.utils.model_inspection import parameter_counts
from src.models.mobilenet_v3_lstm import build_model
from src.training.data import CachedVideoDataset, verify_existing_splits
from src.training.core import seed_everything, seed_worker, configure_stage, make_optimizer, train_epoch, evaluate, save_checkpoint, load_checkpoint, selection_key
from src.evaluation.metrics import write_predictions

OUT = ROOT / 'outputs/phase4'
CHECKPOINTS = ROOT / 'outputs/checkpoints'


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(1048576),b''): h.update(c)
    return h.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False))


def loader(dataset, config, shuffle):
    generator=torch.Generator().manual_seed(config['phase4']['seed'])
    return DataLoader(dataset,batch_size=config['training']['batch_size'],shuffle=shuffle,
                      num_workers=config['training']['num_workers'],worker_init_fn=seed_worker,
                      generator=generator,persistent_workers=False)


def snapshot_protected():
    """Protect this fresh run's local inputs; no historical private workspace required."""
    paths=set()
    for folder,pattern in [('src','*.py'),('scripts','*.py'),('configs','*.yaml'),('data/splits','*.csv')]:
        paths.update(p.resolve() for p in (ROOT/folder).rglob(pattern))
    inventory=ROOT/'outputs/dataset_inventory.csv'
    paths.add(inventory.resolve())
    with inventory.open(newline='') as handle:
        paths.update(Path(row['video_path']).resolve() for row in csv.DictReader(handle))
    return {str(p):digest(p) for p in sorted(paths)}


def assert_protected():
    before=json.loads((OUT/'protected_files_before.json').read_text())
    changed=[p for p,h in before.items() if digest(p)!=h]
    if changed: raise RuntimeError(f'Protected files changed: {changed}')
    return len(before)


def train_stage(stage, model, train_data, val_data, config, device, audit):
    settings=config['phase4'][f'stage_{stage.lower()}']
    seed_everything(config['phase4']['seed'])
    unfrozen=configure_stage(model,stage,settings.get('first_unfrozen_block',11))
    optimizer=make_optimizer(model,settings)
    train_loader,val_loader=loader(train_data,config,True),loader(val_data,config,False)
    history=[]; best_loss=float('inf'); stale=0
    checkpoint=CHECKPOINTS/f'stage_{stage.lower()}_best.pt'
    counts=parameter_counts(model)
    print(f'STAGE {stage}: {counts}; unfrozen backbone parameters: {unfrozen}',flush=True)
    for epoch in range(1,settings['epochs']+1):
        start=time.perf_counter()
        train=train_epoch(model,train_loader,optimizer,device)
        validation,_=evaluate(model,val_loader,device)
        duration=time.perf_counter()-start
        record={'experiment_id':stage,'epoch':epoch,'training_loss':train['loss'],
                'validation_loss':validation['loss'],'training_accuracy':train['accuracy'],
                'validation_accuracy':validation['accuracy'],'head_lr':settings['head_lr'],
                'backbone_lr':settings['backbone_lr'],'epoch_seconds':duration}
        history.append(record)
        with (OUT/f'stage_{stage.lower()}_history.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(record));writer.writeheader();writer.writerows(history)
        if validation['loss'] < best_loss-config['phase4']['min_delta']:
            best_loss=validation['loss'];stale=0
            save_checkpoint(checkpoint,model,{'architecture':'MobileNetV3LSTM','config':config,
                'experiment_id':stage,'epoch':epoch,'seed':config['phase4']['seed'],
                'validation_metrics':validation,'training_metrics':train,'manifest_sha256':audit['manifest_sha256'],
                'unfrozen_backbone_parameters':unfrozen,'device':str(device)},optimizer)
        else: stale+=1
        print(json.dumps({**record,'best_validation_loss':best_loss,'patience_used':stale}),flush=True)
        if stale>=config['phase4']['patience']:
            print(f'Stage {stage}: early stopping at epoch {epoch}',flush=True)
            break
    best=load_checkpoint(checkpoint,model)
    metrics,predictions=evaluate(model,val_loader,device)
    if abs(metrics['loss']-best['validation_metrics']['loss'])>1e-5:
        raise RuntimeError('Checkpoint reload validation differs')
    write_predictions(OUT/f'stage_{stage.lower()}_validation_predictions.csv',predictions)
    result={'experiment_id':stage,'best_epoch':best['epoch'],'epochs_run':len(history),
            'validation_metrics':metrics,'training_metrics_at_best':best['training_metrics'],
            'parameter_count':counts['total'],'trainable_parameters':counts['trainable'],
            'checkpoint':str(checkpoint),'checkpoint_sha256':digest(checkpoint),
            'unfrozen_backbone_parameters':unfrozen,'history':history,
            'freeze_strategy':'all backbone frozen' if stage=='A' else 'features[11:13] trainable; all BN running stats fixed',
            'config':config}
    write_json(OUT/f'stage_{stage.lower()}_result.json',result)
    return result


def train_and_select(config):
    if (OUT/'selection_lock.json').exists():
        raise RuntimeError('Selection already locked; refusing to retrain/tune this run')
    OUT.mkdir(parents=True,exist_ok=True);CHECKPOINTS.mkdir(parents=True,exist_ok=True)
    if not (OUT/'protected_files_before.json').exists():
        write_json(OUT/'protected_files_before.json',snapshot_protected())
    assert_protected()
    splits,audit=verify_existing_splits(ROOT,config)
    write_json(OUT/'split_verification.json',audit)
    print('SPLIT VERIFICATION',json.dumps(audit),flush=True)
    probe=json.loads((OUT/'device_probe.json').read_text())
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':
        raise RuntimeError('Disable implicit MPS fallback before experiments')
    choice='mps' if torch.backends.mps.is_available() and probe['stable'] else 'cpu'
    device=torch.device(choice)
    config=copy.deepcopy(config);config['phase4']['device']=choice
    env={'python':sys.version,'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),
         'device':choice,'platform':platform.platform(),'processor':platform.processor(),
         'seed':config['phase4']['seed'],'cpu_threads':torch.get_num_threads(),
         'mps_fallback':False,'determinism':'Seeds fixed; deterministic algorithms requested with warnings, MPS bitwise identity not guaranteed',
         'started_at':now()}
    write_json(OUT/'environment.json',env);write_json(OUT/'run_config.json',config)
    seed_everything(config['phase4']['seed'])
    train_data=CachedVideoDataset(ROOT,'train',config,splits['train'],True)
    val_data=CachedVideoDataset(ROOT,'val',config,splits['val'],False)
    train_data.prepare();val_data.prepare()
    # Test pixels are not decoded or cached here.
    results=[]
    model=build_model(config).to(device)
    for stage in ('A','B'):
        result_path=OUT/f'stage_{stage.lower()}_result.json'
        if result_path.exists():
            result=json.loads(result_path.read_text())
            if result['config']!=config or digest(result['checkpoint'])!=result['checkpoint_sha256']:
                raise RuntimeError('Completed experiment does not match config/checkpoint')
            load_checkpoint(result['checkpoint'],model)
        else:
            if stage=='B':load_checkpoint(CHECKPOINTS/'stage_a_best.pt',model)
            result=train_stage(stage,model,train_data,val_data,config,device,audit)
        results.append(result)
    selected=min(results,key=selection_key)
    fields=['experiment_id','backbone','freeze_strategy','sequence_length','lstm_hidden','batch_size','optimizer',
            'backbone_lr','head_lr','epochs_run','best_epoch','train_accuracy','val_accuracy','val_precision',
            'val_recall','val_f1','val_specificity','val_apcer','val_bpcer','val_acer','best_val_loss','parameter_count','notes']
    with (ROOT/'outputs/experiment_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for result in results:
            settings=config['phase4'][f"stage_{result['experiment_id'].lower()}"]
            row={k:result[k] for k in ['experiment_id','freeze_strategy','epochs_run','best_epoch','parameter_count']}
            row.update(backbone='mobilenet_v3_small',sequence_length=16,lstm_hidden=256,batch_size=4,optimizer='AdamW',
                backbone_lr=settings['backbone_lr'],head_lr=settings['head_lr'],train_accuracy=result['training_metrics_at_best']['accuracy'],
                best_val_loss=result['validation_metrics']['loss'],notes='Subject independence UNKNOWN; checkpoint by minimum validation loss; no class weighting')
            row.update({f'val_{k}':result['validation_metrics'][k] for k in ['accuracy','precision','recall','f1','specificity','apcer','bpcer','acer']})
            writer.writerow(row)
    load_checkpoint(selected['checkpoint'],model)
    final_path=CHECKPOINTS/'final_mobilenetv3_lstm.pt'
    metadata={'architecture':'MobileNetV3LSTM','sequence_length':16,'image_size':224,'label_mapping':config['labels'],
              'backbone':'mobilenet_v3_small','hidden_size':256,'selected_experiment':selected['experiment_id'],
              'epoch':selected['best_epoch'],'validation_metrics':selected['validation_metrics'],'config':config,
              'seed':42,'manifest_sha256':audit['manifest_sha256'],'selection_priority':['acer ascending','f1 descending','validation loss ascending','parameter count ascending'],
              'selected_at':now(),'subject_independence':'UNKNOWN'}
    save_checkpoint(final_path,model,metadata)
    lock={**metadata,'final_checkpoint':str(final_path),'checkpoint_sha256':digest(final_path),
          'candidate_keys':{r['experiment_id']:list(selection_key(r)) for r in results},
          'protected_files_verified':assert_protected(),'test_evaluations_before_lock':0}
    # Exclusive write makes the selection auditable and prevents silent overwrites.
    with (OUT/'selection_lock.json').open('x') as f:json.dump(lock,f,indent=2)
    print('MODEL SELECTED AND LOCKED',json.dumps(lock),flush=True)


def final_test():
    lock=json.loads((OUT/'selection_lock.json').read_text())
    if digest(lock['final_checkpoint'])!=lock['checkpoint_sha256']:
        raise RuntimeError('Selected checkpoint changed after lock')
    for split,expected in lock['manifest_sha256'].items():
        if digest(ROOT/f'data/splits/{split}.csv')!=expected:raise RuntimeError('Split changed after lock')
    if (OUT/'test_evaluation_started.json').exists():
        raise RuntimeError('Test evaluation already started; refusing repeated test evaluation')
    config=lock['config'];device=torch.device(config['phase4']['device'])
    if device.type=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Locked MPS device unavailable; no device switch permitted')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':raise RuntimeError('Implicit fallback forbidden')
    seed_everything(config['phase4']['seed'])
    splits,audit=verify_existing_splits(ROOT,config)
    with (OUT/'test_evaluation_started.json').open('x') as f:
        json.dump({'started_at':now(),'selection_checkpoint_sha256':lock['checkpoint_sha256'],'evaluation_number':1},f,indent=2)
    test_data=CachedVideoDataset(ROOT,'test',config,splits['test'],False)
    test_data.prepare()
    build_config=copy.deepcopy(config);build_config['model']['pretrained']=False
    model=build_model(build_config).to(device)
    load_checkpoint(lock['final_checkpoint'],model)
    metrics,predictions=evaluate(model,loader(test_data,config,False),device)
    write_predictions(ROOT/'outputs/test_predictions.csv',predictions)
    write_json(OUT/'final_test_metrics.json',{'metrics':metrics,'completed_at':now(),
                'checkpoint_sha256':lock['checkpoint_sha256'],'evaluation_count':1,'device':str(device),
                'protected_files_verified':assert_protected()})
    print('FINAL TEST (ONE EVALUATION)',json.dumps(metrics),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train','test'])
    parser.add_argument('--config',default=ROOT/'configs/phase4.yaml')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.hub.set_dir(str(ROOT/'outputs/torch_cache'))
    if args.action=='train':train_and_select(load_config(args.config))
    else:final_test()


if __name__=='__main__':main()
