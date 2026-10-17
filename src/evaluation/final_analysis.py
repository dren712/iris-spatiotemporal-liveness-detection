"""Read-only verification and nominal Wilson intervals for saved predictions."""
import csv
import math
from statistics import NormalDist
from pathlib import Path
from .metrics import binary_metrics


def wilson_interval(successes, total, confidence=0.95):
    if total <= 0 or not 0 <= successes <= total or not 0 < confidence < 1:
        raise ValueError('Invalid binomial interval inputs')
    z=NormalDist().inv_cdf((1+confidence)/2)
    p=successes/total
    denominator=1+z*z/total
    center=(p+z*z/(2*total))/denominator
    half=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return [max(0.,center-half),min(1.,center+half)]


def verified_predictions(path, manifest_path, expected):
    with Path(path).open(newline='') as f: rows=list(csv.DictReader(f))
    with Path(manifest_path).open(newline='') as f: manifest=list(csv.DictReader(f))
    if len(rows)!=len(manifest) or len({r['video_path'] for r in rows})!=len(rows):
        raise ValueError('Prediction count or uniqueness mismatch')
    lookup={r['video_path']:int(r['label']) for r in manifest}
    for r in rows:
        r['true_label'],r['predicted_label']=int(r['true_label']),int(r['predicted_label'])
        r['prob_real'],r['prob_replay']=float(r['prob_real']),float(r['prob_replay'])
        if lookup.get(r['video_path'])!=r['true_label']: raise ValueError('Manifest mismatch')
        if not all(math.isfinite(r[k]) and 0 <= r[k] <= 1 for k in ('prob_real','prob_replay')):
            raise ValueError('Invalid probabilities')
        if abs(r['prob_real']+r['prob_replay']-1)>1e-6: raise ValueError('Probabilities do not sum to one')
        if int(r['prob_replay']>r['prob_real'])!=r['predicted_label']: raise ValueError('Decision rule mismatch')
    metrics=binary_metrics([r['true_label'] for r in rows],[r['predicted_label'] for r in rows])
    for key,value in metrics.items():
        if isinstance(value,float):
            if abs(value-expected[key])>1e-12: raise ValueError(f'Phase 4 result mismatch: {key}')
        elif value!=expected[key]: raise ValueError(f'Phase 4 result mismatch: {key}')
    return metrics,rows


def proportion_intervals(metrics):
    tn,fp,fn,tp=(metrics[k] for k in ('tn','fp','fn','tp'))
    terms={'accuracy':(tn+tp,tn+fp+fn+tp),'precision':(tp,tp+fp),'recall':(tp,tp+fn),
           'specificity':(tn,tn+fp),'apcer':(fn,tp+fn),'bpcer':(fp,tn+fp)}
    return {k:{'successes':a,'denominator':n,'interval':wilson_interval(a,n)} for k,(a,n) in terms.items() if n}
