import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import pytest,torch,numpy as np
from models import build
from audit import balanced_partition,components,screen_pair,fingerprint
from src.data.split_dataset import verify_splits
from src.evaluation.metrics import binary_metrics

@pytest.mark.parametrize('kind,count',[('A_mean',928162),('B_lstm',1781538)])
def test_dimensions_frozen_and_logits(kind,count):
 torch.set_num_threads(4);m=build(kind,False).eval()
 assert sum(p.numel() for p in m.parameters())==count
 assert all(not p.requires_grad for p in m.backbone.parameters())
 with torch.no_grad():out=m(torch.zeros(2,16,3,224,224))
 assert out.shape==(2,2) and torch.isfinite(out).all()
 assert not any(isinstance(x,torch.nn.Softmax) for x in m.modules())
 if kind=='B_lstm':assert m.lstm.input_size==576 and m.lstm.hidden_size==256 and m.lstm.num_layers==1 and not m.lstm.bidirectional

def test_mean_pooling_is_permutation_invariant():
 m=build('A_mean',False).eval();x=torch.randn(1,16,3,32,32)
 with torch.no_grad():assert torch.allclose(m(x),m(x.flip(1)),atol=1e-6)

def rows():
 return [{'video_path':f'v{i}_{c}','filename':f'v{i}_{c}','sha256':f'h{i}_{c}','class':['real','replay'][c],'label':c,'group_id':f'g{i}'} for i in range(6) for c in [0,1]]

def test_split_deterministic_group_and_hash_isolation():
 a=balanced_partition(rows(),[.6,.2,.2],42,2);b=balanced_partition(rows()[::-1],[.6,.2,.2],42,2)
 assert a==b;assert verify_splits(a)['status']=='PASS'
 for x in a:
  for y in a:
   if x!=y:assert not {r['group_id'] for r in a[x]} & {r['group_id'] for r in a[y]}
 b=copy.deepcopy(a);b['test'][0]['sha256']=b['train'][0]['sha256']
 with pytest.raises(ValueError,match='Duplicate'):verify_splits(b)
 b=copy.deepcopy(a);b['test'][0]['group_id']=b['train'][0]['group_id']
 with pytest.raises(ValueError,match='leakage'):verify_splits(b)

def test_transitive_related_recordings():
 r=rows();components(r,[(r[0]['video_path'],r[1]['video_path']),(r[1]['video_path'],r[2]['video_path'])])
 assert r[0]['group_id']==r[2]['group_id']

def test_metrics_asymmetric_class_denominators():
 m=binary_metrics([0,0,0,0,1,1,1],[0,0,0,1,0,0,1])
 assert m['apcer']==pytest.approx(2/3) and m['bpcer']==.25
 assert m['acer']==pytest.approx((2/3+.25)/2)
 assert m['confusion_matrix']==[[3,1],[2,1]]

def test_duplicate_screen_same_and_distinct():
 rng=np.random.default_rng(42);a=rng.integers(0,255,(16,32,32,3),dtype=np.uint8);b=rng.integers(0,255,a.shape,dtype=np.uint8)
 cfg={'offsets':[-2,-1,0,1,2],'minimum_overlap':14,'phash_mean_max':2,'phash_frame_max':6,'grayscale_mae_max':.02}
 assert screen_pair(fingerprint(a),fingerprint(a),cfg) is not None
 assert screen_pair(fingerprint(a),fingerprint(b),cfg) is None

def test_cache_preprocessing_exactly_matches_established_pipeline():
 from audit import resize_rgb
 from src.data.preprocessing import FramePreprocessor
 from src.training.data import SequenceTransform
 rng=np.random.default_rng(3);bgr=rng.integers(0,256,(108,192,3),dtype=np.uint8)
 pixels=torch.from_numpy(resize_rgb(bgr)).permute(2,0,1).unsqueeze(0)
 actual=SequenceTransform(False)(pixels)[0]
 assert torch.equal(actual,FramePreprocessor(224,'whole')(bgr))

def test_paired_augmentation_is_independent_of_model_rng(tmp_path,monkeypatch):
 import study
 monkeypatch.setattr(study,'EXP',tmp_path)
 (tmp_path/'private').mkdir()
 pixels=np.random.default_rng(5).integers(0,256,(16,224,224,3),dtype=np.uint8)
 np.save(tmp_path/'private/pixels_000.npy',pixels)
 r=[{'cache_index':0,'label':0,'video_path':'synthetic'}]
 torch.manual_seed(1);state=torch.get_rng_state().clone()
 a=study.Pixels(r,42,1,True)[0]['frames']
 assert torch.equal(state,torch.get_rng_state())
 torch.manual_seed(999);b=study.Pixels(r,42,1,True)[0]['frames']
 assert torch.equal(a,b)
 assert not torch.equal(a,study.Pixels(r,42,2,True)[0]['frames'])
