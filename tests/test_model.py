import copy
import pytest
import torch
from torch import nn
from src.models.mobilenet_v3_lstm import MobileNetV3LSTM, build_model
from src.utils.config import load_config


@pytest.fixture(autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize('batch,time,size', [(1,16,224), (2,16,64), (1,32,64), (3,3,64)])
def test_shapes_and_shared_cnn(batch, time, size):
    model = MobileNetV3LSTM(pretrained=False).eval()
    calls, temporal = [], []
    hook = model.backbone.register_forward_pre_hook(lambda _, args: calls.append(tuple(args[0].shape)))
    hook2 = model.lstm.register_forward_pre_hook(lambda _, args: temporal.append(tuple(args[0].shape)))
    with torch.inference_mode():
        out = model(torch.randn(batch,time,3,size,size))
    hook.remove(); hook2.remove()
    assert out.shape == (batch,2) and torch.isfinite(out).all()
    assert calls == [(batch*time,3,size,size)]
    assert temporal == [(batch,time,576)]
    assert model.feature_dim == model.lstm.input_size == 576


def test_no_softmax_and_explicit_dropout():
    model = MobileNetV3LSTM(pretrained=False)
    assert not any(isinstance(m,(nn.Softmax,nn.LogSoftmax)) for m in model.modules())
    assert model.dropout.p == .3 and model.lstm.dropout == 0
    assert model.lstm.batch_first
    assert isinstance(model.backbone.classifier, nn.Identity)


@pytest.mark.parametrize('frozen', [True, False])
def test_backward_and_freeze(frozen):
    model = MobileNetV3LSTM(pretrained=False,freeze_backbone=frozen).train()
    assert all(p.requires_grad == (not frozen) for p in model.backbone.parameters())
    assert model.backbone.training == (not frozen)
    buffers = {k:v.clone() for k,v in model.backbone.named_buffers()}
    loss = nn.CrossEntropyLoss()(model(torch.randn(2,3,3,64,64)),torch.tensor([0,1]))
    assert torch.isfinite(loss)
    loss.backward()
    for name,p in model.named_parameters():
        if frozen and name.startswith('backbone.'):
            assert p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()
    if frozen:
        assert all(torch.equal(v,buffers[k]) for k,v in model.backbone.named_buffers())
    model.set_backbone_frozen(not frozen)
    assert all(p.requires_grad == frozen for p in model.backbone.parameters())
    assert all(p.grad is None for p in model.backbone.parameters())
    model.eval()
    assert not model.backbone.training
    model.train()
    assert model.backbone.training == frozen


@pytest.mark.parametrize('bidirectional,layers', [(False,2),(True,1),(True,2)])
def test_last_layer_hidden_state(bidirectional,layers):
    model = MobileNetV3LSTM(pretrained=False,lstm_num_layers=layers,bidirectional=bidirectional).eval()
    observed = {}
    def record_lstm(_,args,output):
        observed['hidden'] = output[1][0]
    def record_head(_,args):
        observed['representation'] = args[0]
    a=model.lstm.register_forward_hook(record_lstm)
    b=model.classifier.register_forward_pre_hook(record_head)
    with torch.inference_mode():
        out=model(torch.randn(2,3,3,64,64))
    a.remove();b.remove()
    hidden=observed['hidden']
    expected=torch.cat((hidden[-2],hidden[-1]),dim=1) if bidirectional else hidden[-1]
    assert torch.equal(observed['representation'],expected)
    assert out.shape==(2,2)


def test_config_consistency():
    config=copy.deepcopy(load_config())
    config['model']['pretrained']=False
    assert build_model(config).feature_dim==576
    config['model']['sequence_length']=32
    with pytest.raises(ValueError,match='must agree'):
        build_model(config)


@pytest.mark.parametrize('shape', [(1,3,224,224),(1,16,1,64,64),(1,0,3,64,64)])
def test_invalid_input(shape):
    model=MobileNetV3LSTM(pretrained=False)
    with pytest.raises(ValueError,match='Expected'):
        model(torch.empty(shape))
