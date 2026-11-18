import json,hashlib,torch,numpy as np,pandas as pd
from pathlib import Path
b=Path('color-dataset/reviewer_analysis/multiseed_fixedsplit/fixedsplit42_5seeds_20261110_204832_bc5039'); out=Path('color-dataset/reviewer_analysis/checkpoint_comparison_20261116');out.mkdir(exist_ok=True)
a=torch.load(b/'inputs/formal_cspnet_reference.pt',map_location='cpu',weights_only=False);n=torch.load(b/'runs/cspnet/seed_42/best.pt',map_location='cpu',weights_only=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def differences(x,y,path=''):
 if isinstance(x,dict) and isinstance(y,dict):
  return [z for k in x.keys()|y.keys() for z in (differences(x[k],y[k],path+'.'+str(k)) if k in x and k in y else [path+'.'+str(k)])]
 if isinstance(x,(list,tuple)) and isinstance(y,(list,tuple)):
  return [path] if len(x)!=len(y) else [z for i,(v,w) in enumerate(zip(x,y)) for z in differences(v,w,path+f'[{i}]')]
 try:return [] if np.array_equal(np.asarray(x),np.asarray(y),equal_nan=True) else [path]
 except (TypeError,ValueError):return [] if np.array_equal(np.asarray(x),np.asarray(y)) else [path]
s={'checkpoint_hashes':{'old':sha(b/'inputs/formal_cspnet_reference.pt'),'new':sha(b/'runs/cspnet/seed_42/best.pt')},'input_hashes':{p.name:sha(p) for p in (b/'inputs').glob('*.csv') if p.name in ['archived_training_table.csv','rules_0.csv','rules_1.csv']},'args_differences':{k:[a['training_args'].get(k),n['training_args'].get(k)] for k in a['training_args'].keys()|n['training_args'].keys() if a['training_args'].get(k)!=n['training_args'].get(k)},'model_config_differences':differences(a['model_config'],n['model_config']),'encoder_differences':differences(a['encoder'],n['encoder']),'target_scaler_differences':differences(a['target_scaler'],n['target_scaler']),'split_sizes':[a['split_sizes'],n['split_sizes']],'new_environment':n['environment']}
s['splits']={}
for split in ['val','test']:
 old=pd.read_csv(b/f'inputs/formal_cspnet_{split}_predictions.csv',float_precision='round_trip').set_index('label');new=pd.read_csv(b/f'runs/cspnet/seed_42/predictions_{split}.csv',float_precision='round_trip').set_index('sample_id')
 assert old.index.is_unique and new.index.is_unique
 cols=['true_L','true_a','true_b'];s['splits'][split]={'n_old':len(old),'n_new':len(new),'same_id_set':set(old.index)==set(new.index),'same_order':list(old.index)==list(new.index),'max_target_difference':float(np.max(np.abs(old.loc[new.index,cols].to_numpy()-new[cols].to_numpy())))}
s['source_comparison']=[]
for p in (b/'source_snapshot/archive_project/src/color_mix').glob('*.py'):
 q=Path('color-dataset_reproduce_520_currentcode_olddata/src/color_mix')/p.name
 s['source_comparison'].append({'file':p.name,'snapshot_sha256':sha(p),'archive_sha256':sha(q) if q.exists() else None,'equal':q.exists() and sha(p)==sha(q)})
s['weights']={'tensor_count':len(a['model_state']),'same_keys':a['model_state'].keys()==n['model_state'].keys(),'same_shapes':all(a['model_state'][k].shape==n['model_state'][k].shape for k in a['model_state']),'different_tensor_count':sum(not torch.equal(v,n['model_state'][k]) for k,v in a['model_state'].items()),'parameter_elements':sum(v.numel() for v in a['model_state'].values())}
for label,cp,mp in [('old',a,b/'inputs/formal_cspnet_metrics.json'),('new',n,b/'runs/cspnet/seed_42/metrics.json')]:
 m=json.loads(mp.read_text(encoding='utf-8'));best=float('inf');epoch=-1
 for row in m['history']:
  v=row['val']['delta_e76_mean']
  if v<best-cp['training_args']['min_delta']:best=v;epoch=row['epoch']
 s[label+'_selection']={'recorded_best_epoch':cp['best_epoch'],'replayed_best_epoch':epoch,'recorded_best_val':cp['best_val_delta_e76'],'replayed_best_val':best,'trained_epochs':len(m['history'])}
(out/'comparison.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in s.items() if k not in ['args_differences','new_environment','source_comparison']},ensure_ascii=False,indent=2));print('source_all_equal',all(x['equal'] for x in s['source_comparison']))
