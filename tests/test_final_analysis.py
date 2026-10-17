import csv
import pytest
from src.evaluation.final_analysis import wilson_interval,verified_predictions,proportion_intervals
from src.evaluation.metrics import binary_metrics


def test_wilson_perfect_accuracy():
    lower,upper=wilson_interval(34,34)
    assert lower==pytest.approx(.8984854458466762)
    assert upper==1


def test_zero_errors_uncertainty():
    lo,hi=wilson_interval(0,17)
    assert lo==pytest.approx(0,abs=1e-15) and hi>.18
    m=proportion_intervals(binary_metrics([0]*17+[1]*17,[0]*17+[1]*17))
    assert m['apcer']['denominator']==17 and m['bpcer']['denominator']==17
    assert 'acer' not in m and 'f1' not in m


@pytest.mark.parametrize('successes,n',[(1,0),(-1,10),(11,10)])
def test_invalid_wilson(successes,n):
    with pytest.raises(ValueError):wilson_interval(successes,n)


def test_saved_prediction_mismatch_stops(tmp_path):
    manifest=tmp_path/'manifest.csv';pred=tmp_path/'pred.csv'
    manifest.write_text('video_path,class,label\na,real,0\nb,replay,1\n')
    pred.write_text('video_path,true_label,predicted_label,prob_real,prob_replay\na,0,0,0.9,0.1\nb,1,1,0.2,0.8\n')
    expected=binary_metrics([0,1],[0,1])
    assert verified_predictions(pred,manifest,expected)[0]['accuracy']==1
    expected['accuracy']=.5
    with pytest.raises(ValueError,match='mismatch'):verified_predictions(pred,manifest,expected)
