"""Evaluate the frozen formal checkpoint; no training or model selection."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('bundle',type=Path)
    p.add_argument('--label',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],required=True)
    a=p.parse_args();b=a.bundle.resolve();out=b/'runs'/a.label
    assert out.is_dir()
    if a.device=='cpu':sys.path.insert(0,str(b/'vendor'))
    sys.path.insert(0,str(b/'source/src'))
    import torch,numpy as np,pandas as pd
    from color_mix import train as trainer
    from color_mix.data import make_loader
    from color_mix.model import ResidualSymmetricMixNet
    from color_mix.features import StandardScaler,PigmentFeatureEncoder
    from colour.difference import delta_E_CIE2000
    from colour.utilities import domain_range_scale
    if a.device=='cpu':
        torch.set_num_threads(6);torch.set_num_interop_threads(6)
    assert a.device!='cuda' or torch.cuda.is_available()
    cp=torch.load(b/'inputs/formal_cspnet_reference.pt',map_location='cpu',weights_only=False)
    args=cp['training_args'].copy()
    args.update(lab_csv=str(b/'inputs/archived_training_table.csv'),train_csv=str(b/'inputs/archived_training_table.csv'))
    tr,va,te,_=trainer._load_record_splits(argparse.Namespace(**args))
    encoder=PigmentFeatureEncoder.from_dict(cp['encoder']);scaler=StandardScaler.from_dict(cp['target_scaler'])
    cfg=cp['model_config']
    model=ResidualSymmetricMixNet(**{k:cfg[k] for k in ['numeric_dim','pigment_hidden_dim','pigment_output_dim','pair_hidden_dim','dropout','output_dim','head_type','residual_blocks']})
    model.load_state_dict(cp['model_state'],strict=True);model.to(a.device).eval()
    rows=[]
    for split,records in [('val',va),('test',te)]:
        pred=[]
        with torch.no_grad():
            for batch in make_loader(records,encoder,scaler,batch_size=64,shuffle=False):
                pred.append(scaler.inverse_transform(model({k:v.to(a.device) for k,v in batch.items()}).cpu().numpy()))
        pred=np.concatenate(pred).astype(float);true=np.stack([r.target_lab for r in records]).astype(float)
        de76=np.linalg.norm(pred-true,axis=1)
        with domain_range_scale('reference'):de00=np.asarray(delta_E_CIE2000(pred,true,textiles=False))
        values=[{'sample_id':r.label,**{f'true_{ax}':true[i,j] for j,ax in enumerate(['L','a','b'])},
                 **{f'pred_{ax}':pred[i,j] for j,ax in enumerate(['L','a','b'])},'de76':de76[i],'de00':de00[i]} for i,r in enumerate(records)]
        pd.DataFrame(values).to_csv(out/f'frozen_formal_predictions_{split}.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
        old=pd.read_csv(b/f'inputs/formal_cspnet_{split}_predictions.csv',encoding='utf-8-sig',float_precision='round_trip').set_index('label')
        old_pred=old.loc[[r.label for r in records],['pred_L','pred_a','pred_b']].to_numpy(float)
        rows.append({'split':split,'mae_Lab':float(np.abs(pred-true).mean()),'mean_de76':float(de76.mean()),
                     'mean_de00':float(de00.mean()),'max_abs_lab_difference_from_formal_saved_predictions':float(np.max(np.abs(pred-old_pred))),
                     'mean_abs_lab_difference_from_formal_saved_predictions':float(np.mean(np.abs(pred-old_pred))),
                     'checkpoint_sha256':hashlib.sha256((b/'inputs/formal_cspnet_reference.pt').read_bytes()).hexdigest()})
    (out/'frozen_formal_evaluation.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
