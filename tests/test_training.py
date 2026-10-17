import csv
import hashlib
import torch
from torch import nn
from torch.utils.data import DataLoader
import pytest
from src.evaluation.metrics import binary_metrics, write_predictions
from src.training.core import train_epoch, evaluate, save_checkpoint, load_checkpoint, configure_stage, make_optimizer, selection_key, seed_everything
from src.training.data import SequenceTransform
from src.models.mobilenet_v3_lstm import MobileNetV3LSTM
from src.utils.config import PROJECT


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=nn.Linear(3,4)
        self.head=nn.Linear(4,2)
    def forward(self,x):return self.head(self.backbone(x))


def tiny_loader():
    return DataLoader([{'frames':torch.tensor([i/4,1.,0.]),'label':i%2,'video_path':f'{i}.mp4'} for i in range(8)],batch_size=4)


def test_training_step_and_validation():
    model=TinyModel();optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    before=model.head.weight.detach().clone()
    result=train_epoch(model,tiny_loader(),optimizer,torch.device('cpu'))
    assert result['n']==8 and result['loss']>0 and not torch.equal(before,model.head.weight)
    before={k:v.clone() for k,v in model.state_dict().items()}
    metrics,rows=evaluate(model,tiny_loader(),torch.device('cpu'))
    assert metrics['n']==8 and len(rows)==8 and not model.training
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert all(abs(r['prob_real']+r['prob_replay']-1)<1e-6 for r in rows)


def test_checkpoint_roundtrip(tmp_path):
    model=TinyModel();path=tmp_path/'model.pt'
    save_checkpoint(path,model,{'epoch':3,'seed':42})
    other=TinyModel();payload=load_checkpoint(path,other)
    assert payload['epoch']==3
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items())


def test_apcer_bpcer_orientation():
    # TN=3, FP=1; FN=2, TP=4. Attack error differs from bona fide error.
    m=binary_metrics([0]*4+[1]*6,[0,0,0,1,0,0,1,1,1,1])
    assert m['confusion_matrix']==[[3,1],[2,4]]
    assert m['accuracy']==.7 and m['precision']==.8
    assert m['recall']==pytest.approx(4/6) and m['specificity']==.75
    assert m['apcer']==pytest.approx(2/6) and m['bpcer']==.25
    assert m['acer']==pytest.approx((2/6+.25)/2)
    assert m['f1']==pytest.approx(8/11)


@pytest.mark.parametrize('pred,apcer,bpcer', [([0,0,0,0],1.,0.),([1,1,1,1],0.,1.),([0,0,1,1],0.,0.),([1,1,0,0],1.,1.)])
def test_metric_extremes(pred,apcer,bpcer):
    m=binary_metrics([0,0,1,1],pred)
    assert m['apcer']==apcer and m['bpcer']==bpcer and m['acer']==(apcer+bpcer)/2


def test_invalid_metrics():
    with pytest.raises(ValueError):binary_metrics([0,0],[0,1])
    with pytest.raises(ValueError):binary_metrics([0,1],[0,2])


def test_prediction_csv(tmp_path):
    row={'video_path':'name, with space.mp4','true_label':1,'predicted_label':0,'prob_real':.7,'prob_replay':.3}
    path=tmp_path/'predictions.csv';write_predictions(path,[row])
    rows=list(csv.DictReader(path.open()))
    assert rows[0]['video_path']==row['video_path'] and float(rows[0]['prob_replay'])==.3


def test_sequence_augmentation_consistency():
    frame=torch.randint(0,256,(1,3,24,24),dtype=torch.uint8).repeat(16,1,1,1)
    transform=SequenceTransform(True)
    seed_everything(42);a=transform(frame)
    seed_everything(42);b=transform(frame)
    assert torch.equal(a,b) and torch.equal(a[0],a[-1])
    deterministic=SequenceTransform(False)
    assert torch.equal(deterministic(frame),deterministic(frame))
    assert not torch.equal(a,deterministic(frame))


def test_partial_finetuning_groups():
    model=MobileNetV3LSTM(pretrained=False)
    names=configure_stage(model,'B',11)
    assert names and all(n.startswith(('features.11.','features.12.')) for n in names)
    assert all(not p.requires_grad for p in model.backbone.features[:11].parameters())
    opt=make_optimizer(model,{'head_lr':1e-4,'backbone_lr':1e-5,'weight_decay':1e-4})
    assert {g['name']:g['lr'] for g in opt.param_groups}=={'backbone':1e-5,'head':1e-4}
    params=[id(p) for g in opt.param_groups for p in g['params']]
    assert len(params)==len(set(params))
    assert set(params)=={id(p) for p in model.parameters() if p.requires_grad}


def test_validation_only_selection_priority():
    def result(name,acer,f1,loss):
        return {'experiment_id':name,'parameter_count':10,'validation_metrics':{'acer':acer,'f1':f1,'loss':loss}}
    a=result('A',.1,.8,.2);b=result('B',.2,.9,.1)
    assert min([a,b],key=selection_key)==a
    b=result('B',.1,.9,.3);assert min([a,b],key=selection_key)==b
    b=result('B',.1,.8,.1);assert min([a,b],key=selection_key)==b


def test_existing_manifests_preserved():
    import json
    historical=PROJECT/'outputs/phase3/protected_files_before.json'
    if not historical.exists():
        pytest.skip('Private historical manifests are intentionally not distributed')
    saved=json.loads(historical.read_text())
    for split,n in [('train',160),('val',34),('test',34)]:
        path=(PROJECT/f'data/splits/{split}.csv').resolve()
        assert hashlib.sha256(path.read_bytes()).hexdigest()==saved[str(path)]
        assert len(list(csv.DictReader(path.open())))==n
