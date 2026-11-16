"""Reports/plots from saved predictions and timings only; never infer or train."""
import csv,json,re,os
import numpy as np
from common import *
os.environ.setdefault('MPLCONFIGDIR',str(EXP/'private/matplotlib_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.evaluation.metrics import binary_metrics
from src.evaluation.final_analysis import wilson_interval
NAMES={'A_mean':'MobileNetV3 + Mean Pooling','B_lstm':'MobileNetV3 + LSTM'}
METRICS=['accuracy','precision','recall','f1','specificity','apcer','bpcer','acer']

def md(headers,rows):
 return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n'
def metric(value):return f'{100*value:.2f}'
def fmt(summary):return f"{100*summary['mean']:.2f} ± {100*summary['sd']:.2f}"
def save(fig,name):
 fig.savefig(EXP/f'figures/{name}.png',dpi=300,bbox_inches='tight');plt.close(fig)

def analyze():
 results=read(EXP/'metrics/results.json');cfg=protocol();groups={k:[r for r in results if r['model']==k] for k in NAMES};aggregate={}
 # Verify saved metrics from private authoritative predictions; no additional test call.
 for r in results:
  for split in ['validation','test']:
   p=read(EXP/f"private/{r['model']}_seed{r['seed']}_{split}_predictions.json")
   m=binary_metrics([x['true_label'] for x in p],[x['predicted_label'] for x in p])
   for k,v in m.items():assert v==r[split][k],(r['model'],split,k)
   assert wilson_interval(m['tn']+m['tp'],m['n'])==r[f'{split}_accuracy_ci95']
 for k,rows in groups.items():
  aggregate[k]={s:{m:{'mean':float(np.mean([r[s][m] for r in rows])),'sd':float(np.std([r[s][m] for r in rows],ddof=1))} for m in METRICS} for s in ['validation','test']}
 differences={}
 for s in ['validation','test']:
  differences[s]={}
  for m in METRICS:
   vals=[next(r[s][m] for r in groups['B_lstm'] if r['seed']==seed)-next(r[s][m] for r in groups['A_mean'] if r['seed']==seed) for seed in cfg['training_seeds']]
   differences[s][m]={'mean':float(np.mean(vals)),'sd':float(np.std(vals,ddof=1)),'paired_seed_differences':vals}
 write(EXP/'metrics/aggregate_results.json',{'models':aggregate,'B_minus_A':differences,'n_seeds':3,'seed_sd_scope':'Same held-out videos; not three independent datasets or a population uncertainty interval'})
 with (EXP/'metrics/aggregate_results.csv').open('w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['model','split','metric','mean','sample_sd'])
  for k in groups:
   for s in ['validation','test']:
    for m in METRICS:writer.writerow([k,s,m,aggregate[k][s][m]['mean'],aggregate[k][s][m]['sd']])
 return results,groups,aggregate,differences

def figures(results,groups,agg,bench):
 plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for ax,k in zip(axes,NAMES):
  for i,r in enumerate(groups[k]):
   h=read(EXP/f"metrics/{k}_seed{r['seed']}_history.json");x=[a['epoch'] for a in h]
   ax.plot(x,[a['validation_loss'] for a in h],label=f"Validation seed {r['seed']}",color=f'C{i}')
   ax.plot(x,[a['training_loss'] for a in h],linestyle='--',color=f'C{i}',alpha=.6)
   ax.axvline(r['best_epoch'],color=f'C{i}',linewidth=.7,alpha=.5)
  ax.set(title=NAMES[k],xlabel='Epoch',ylabel='Cross-entropy loss',ylim=(0,None));ax.legend(fontsize=8)
 fig.suptitle('All seeded runs: solid validation, dashed training; vertical lines = selected epochs')
 save(fig,'validation_learning_curves')
 for k in NAMES:
  fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained');vmax=max(max(row) for r in groups[k] for row in r['test']['confusion_matrix'])
  for ax,r in zip(axes,groups[k]):
   cm=np.array(r['test']['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=vmax)
   for i in [0,1]:
    for j in [0,1]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=15,color='white' if cm[i,j]>vmax/2 else 'black')
   ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Real','Replay'],yticklabels=['Real','Replay'],xlabel='Predicted class',ylabel='True class',title=f"Seed {r['seed']}; n={r['test']['n']}")
  fig.suptitle(NAMES[k]+': one test pass per selected checkpoint')
  save(fig,'cnn_only_confusion_matrix' if k=='A_mean' else 'cnn_lstm_confusion_matrix')
 for metrics,name,title in [(['accuracy','f1'],'accuracy_f1_comparison','Test performance'),(['apcer','bpcer','acer'],'pad_error_comparison','Test PAD error rates')]:
  fig,ax=plt.subplots(figsize=(7,4),layout='constrained');x=np.arange(len(metrics));w=.32
  for i,k in enumerate(NAMES):
   means=[100*agg[k]['test'][m]['mean'] for m in metrics];sd=[100*agg[k]['test'][m]['sd'] for m in metrics]
   ax.bar(x+(i-.5)*w,means,w,yerr=sd,capsize=4,label=NAMES[k],color=f'C{i}')
   for j,m in enumerate(metrics):
    ax.scatter(np.full(3,x[j]+(i-.5)*w),[100*r['test'][m] for r in groups[k]],color='black',s=14,zorder=4)
  ax.set(xticks=x,xticklabels=[m.upper() for m in metrics],ylabel='Percent',ylim=(0,110),title=title+' (mean ± seed SD; dots = individual seeds)');ax.legend(fontsize=8)
  save(fig,name)
 fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
 totals=[groups[k][0]['parameters'] for k in NAMES];train=[groups[k][0]['trainable_parameters'] for k in NAMES]
 ax.bar(range(2),np.array(totals)/1e6,label='Total',color=['C0','C1']);ax.scatter(range(2),np.array(train)/1e6,marker='D',color='black',label='Trainable')
 for i,n in enumerate(totals):ax.text(i,n/1e6+.03,f'{n:,}',ha='center')
 ax.set(xticks=range(2),xticklabels=['Mean pooling','LSTM'],ylabel='Millions of parameters',ylim=(0,max(totals)/1e6*1.2),title='Same frozen encoder; different aggregation heads');ax.legend()
 save(fig,'parameter_count_comparison')
 fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained');devices=sorted({r['device'] for r in bench['runs']})
 for ax,scope in zip(axes,['model_only','e2e']):
  for i,k in enumerate(NAMES):
   points=[next(r for r in bench['runs'] if r['model']==k and r['device']==d) for d in devices]
   s=[r['model_only'] if scope=='model_only' else r['e2e']['total'] for r in points]
   ax.bar(np.arange(len(devices))+(i-.5)*.34,[r['mean_ms'] for r in s],.34,yerr=[r['sd_ms'] for r in s],capsize=3,label=NAMES[k])
  ax.set(xticks=np.arange(len(devices)),xticklabels=[d.upper() for d in devices],ylabel='Mean latency (ms/video)',ylim=(0,None),title='Model only' if scope=='model_only' else 'End-to-end file processing');ax.legend(fontsize=8)
 fig.suptitle('Prespecified seed 42; error bars = timing sample SD')
 save(fig,'latency_comparison')

def reports(results,groups,agg,diff,bench):
 comparison=md(['Model','Temporal strategy','Parameters','Accuracy %','F1 %','APCER %','BPCER %','ACER %'],[[NAMES[k],'Mean of 16 frame features' if k=='A_mean' else 'LSTM 256',f"{groups[k][0]['parameters']:,}",*[fmt(agg[k]['test'][m]) for m in ['accuracy','f1','apcer','bpcer','acer']]] for k in NAMES])
 full=md(['Model','Metric','Validation mean±SD %','Test mean±SD %'],[[NAMES[k],m,fmt(agg[k]['validation'][m]),fmt(agg[k]['test'][m])] for k in NAMES for m in METRICS])
 seeds=md(['Model','Seed','Best epoch/ran','Accuracy %','Precision %','Recall %','F1 %','Specificity %','APCER %','BPCER %','ACER %','Wilson95% accuracy'],[[r['model'],r['seed'],f"{r['best_epoch']}/{r['epochs_run']}",*[metric(r['test'][m]) for m in METRICS],f"{100*r['test_accuracy_ci95'][0]:.2f}–{100*r['test_accuracy_ci95'][1]:.2f}%"] for r in results])
 delta=md(['Metric','B−A mean ± paired-seed SD (percentage points)','Seed42 /123 /2026 differences'],[[m,fmt(diff['test'][m]),' / '.join(f'{100*x:+.2f}' for x in diff['test'][m]['paired_seed_differences'])] for m in ['accuracy','f1','apcer','bpcer','acer']])
 cms=md(['Model','Seed','Matrix [[TN,FP],[FN,TP]]'],[[r['model'],r['seed'],r['test']['confusion_matrix']] for r in results])
 text='# Controlled ablation results\n\n'+comparison+'\nAll values are observed on one fixed retrospective split; mean ± sample SD across all three training seeds. No best seed is promoted. Each checkpoint was selected using validation loss and evaluated once on test.\n\n## All metrics\n\n'+full+'\n## Individual runs\n\n'+seeds+'\n## Paired differences\n\n'+delta+'\nPositive Accuracy/F1 differences favor LSTM; negative APCER/BPCER/ACER differences favor LSTM. No significance test was conducted. Three seeds share the same test videos and only two connected test groups; seed variability is not population uncertainty.\n\n## Confusion matrices\n\n'+cms+'\nEach matrix concerns 65 videos; no matrix pools seeds into 195 independent videos. Wilson intervals are nominal binomial descriptions, not valid subject- or date-cluster confidence guarantees. A zero seed SD is not proof of equivalence or certainty.\n'
 (EXP/'reports/ablation_results.md').write_text(text)
 (EXP/'reports/local_comparison_table.md').write_text(comparison)
 complexity=md(['Model','Seed','Total params','Trainable params','Checkpoint bytes','Decimal MB'],[[r['model'],r['seed'],r['parameters'],r['trainable_parameters'],r['checkpoint_bytes'],f"{r['checkpoint_bytes']/1e6:.6f}"] for r in results])
 timing=md(['Model','Device','Forward mean ms','Median ms','SD ms','Min ms','Max ms','Videos/s','E2E mean ms','E2E videos/s','Decode/preprocess ms','E2E inference ms'],[[r['model'],r['device'],*[f"{r['model_only'][m]:.3f}" for m in ['mean_ms','median_ms','sd_ms','min_ms','max_ms','videos_per_second']],f"{r['e2e']['total']['mean_ms']:.3f}",f"{r['e2e']['total']['videos_per_second']:.3f}",f"{r['e2e']['decode']['mean_ms']:.3f}",f"{r['e2e']['inference']['mean_ms']:.3f}"] for r in bench['runs']])
 (EXP/'reports/model_complexity.md').write_text('# Measured model complexity and timing\n\n'+complexity+'\n'+timing+f"\nHardware: {bench['hardware']}; RAM bytes: {bench['ram_bytes']}; platform: {bench['platform']}; torch: {bench['torch']}; OpenCV: {bench['opencv']}.\n\n"+bench['protocol']+'\n\nSame batch 1 / 16 frames / 224×224 / float32, 10 warmups, 50 forward measurements; 18 end-to-end video runs per model/device. Timing bars show sample SD; throughput is reciprocal mean latency in videos/s, not capture FPS. Checkpoints include metadata and buffers, no optimizer state. Trainable totals reflect frozen encoders. These are newly measured, not copied from historical timings. FLOPs and isolated peak memory were not measured.\n')
 summary=read(EXP/'metrics/split_audit.json');decision=read(EXP/'metrics/decision.json')
 final='# Phase2 experimental validation — final report\n\n'+decision['summary']+'\n\n## Dataset and protocol\n\n'+md(['Split','Real','Replay','Total','Connected groups'],[[s,r['real'],r['replay'],r['n'],r['groups']] for s,r in summary['splits'].items()])+f"\n234 raw readable videos; 228 unique; 6 exact copies excluded from manifests; 0 unreadable. Exact/prefix isolation passes; strict near-duplicate screen found {summary['strict_near_duplicate_candidates']} candidates. Replay-date groups are disjoint; bona fide date is shared. Subject-level independence could not be verified.\n\n## Main comparison\n\n"+comparison+'\n'+delta+'\n## Seed-level evidence\n\n'+seeds+'\n'+cms+'\n## Complexity and performance\n\n'+complexity+'\n'+timing+'\n## Interpretation and decision gate\n\n'+decision['interpretation']+'\n\n'+decision['recommendation']+'\n\n## External comparisons and Experiment C\n\nPublished baseline used for contextual comparison only; no local reproduction was claimed. See `external_literature.md` and `../metrics/external_literature.csv` for five distinct external settings. No external model was trained and no mixed-dataset accuracy ranking was created.\n\n## Limitations\n\nOnly 8 connected groups and 2 test groups; unknown subjects/devices; single bona fide acquisition date; potential session/class/background/display confounding; near-duplicate screen is not exhaustive; whole-frame aspect distortion; one fixed retrospective split; 65 videos are not 65 independent sessions. Some new test examples were used in old development. No old checkpoint was reused, but this is not external confirmation. Three training seeds characterize optimization variability only. The aggregation ablation also changes head capacity, so it does not isolate temporal ordering from parameter count. Shared hyperparameters provide controlled conditions but are not proven optimal for either model. Wilson intervals assume independent Bernoulli trials and are nominal here. No formal statistical significance or equivalence claim is made. No target accuracy was used in splitting, training or reporting.\n\n## Verification and preserved work\n\nExisting suite initially 61 passed. Final combined suite 70 passed, including new shape,mean-invariance,metric orientation,deterministic group/duplicate isolation,near-duplicate screening,preprocessing equivalence and paired augmentation tests. Historical hashes are verified in the completion audit. Paper, previous figures,checkpoints, raw videos and public Git history were not changed. No GitHub upload occurred.\n\n## Artifacts and reproduction\n\nAll paths below are relative to `experiments/phase2_validation/`:\n\n- `configs/protocol.json`: prespecified configuration.\n- `reports/initial_project_audit.md`, `split_audit.md`, `experiment_protocol.md`: audit/protocol.\n- `reports/ablation_results.md`, `model_complexity.md`, `external_literature.md`, `local_comparison_table.md`: detailed findings.\n- `metrics/results.csv`, `results.json`, `aggregate_results.csv`, `aggregate_results.json`: every run and aggregate.\n- `metrics/benchmarks.json` and per-model/device files: raw timing values without private names.\n- `figures/`: seven 300-dpi figures from saved results.\n- `logs/`: local audit/training/test/benchmark/test-suite logs.\n- `private/`: restricted inputs, manifests, hashes, predictions and locks; never public.\n- `checkpoints/`: six selected checkpoints; never public without a separate review.\n\nCommands were `python code/audit.py`, `python code/study.py fit`, then `python code/study.py test`, `python code/benchmark.py`, `python code/report.py` using the project virtual environment. Test/selection markers intentionally prohibit re-running the completed experiment; use a separate study directory for any future independently specified experiment.\n'
 (EXP/'reports/final_phase2_report.md').write_text(final)

def main():
 results,groups,agg,diff=analyze();bench=read(EXP/'metrics/benchmarks.json')
 figures(results,groups,agg,bench);reports(results,groups,agg,diff,bench)
 print(json.dumps({'aggregate':agg,'differences':diff},indent=2))
if __name__=='__main__':main()
