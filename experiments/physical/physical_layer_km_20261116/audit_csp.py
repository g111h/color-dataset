"""Read-only preparation, substrate and self-pair provenance audit."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
WORK=next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
PROJECT=WORK
FROZEN=WORK/'experiments/formal/revision_round_20261116/comparison/inputs/archived_training_table.csv'
RULES=WORK/'experiments/formal/revision_round_20261116/comparison/inputs/rules_0.csv'
RAW=PROJECT/'data_origin/数据集——光谱原始数据'
os.environ['MPLCONFIGDIR']=str(ROOT/'cache/matplotlib')
sys.path.insert(0,str(WORK/'experiments/formal/revision_round_20261116/comparison/source_snapshot/archive_project/src'))
from color_mix.spectrum_lab import reflectance_to_lab


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_spectrum(path):
    table=pd.read_csv(path,float_precision='round_trip') if path.suffix=='.csv' else pd.read_excel(path)
    waves=pd.to_numeric(table.iloc[:,0],errors='coerce').to_numpy(float)
    values=pd.to_numeric(table.iloc[:,1],errors='coerce').to_numpy(float)
    good=np.isfinite(waves)&np.isfinite(values)
    waves,values=waves[good],values[good]
    if len(np.unique(waves))!=len(waves):
        raise ValueError(f'Duplicate measured wavelengths in {path}')
    order=np.argsort(waves)
    return waves[order],values[order]


def sample_candidates(label):
    result=[]
    for folder in RAW.iterdir():
        if not folder.is_dir():
            continue
        # Existing construction code prefers CSV to XLSX for the same stem.
        options=[folder/(label+suffix) for suffix in ['.csv','.xlsx']]
        existing=[p for p in options if p.exists()]
        if existing:
            result.append(existing[0])
    return result


def baseline_for(path):
    for suffix in ['.csv','.xlsx']:
        candidate=path.parent/('baseline'+suffix)
        if candidate.exists():
            return candidate
    return None


if __name__=='__main__':
    (ROOT/'audit').mkdir(exist_ok=True)
    frozen=pd.read_csv(FROZEN,float_precision='round_trip')
    single=frozen[~frozen.Label.str.contains('+',regex=False)].set_index('Label')
    mixtures=frozen[frozen.Label.str.contains('+',regex=False)].set_index('Label')
    rules=pd.read_csv(RULES).set_index('编号')
    assert len(single)==48 and len(mixtures)==896
    state_metadata=rules.loc[single.index].copy()
    state_metadata.to_csv(ROOT/'audit/state_preparation_metadata.csv',encoding='utf-8-sig')
    protocol=[]
    for label in mixtures.index:
        a,b=label.split('+')
        mineral=sum(int(c.split('-')[0][1:])<=7 for c in [a,b])
        protocol.append({'Combination ID':label,'State A':a,'State B':b,
            'Material group':{2:'MM',1:'MN',0:'NN'}[mineral],
            'Preparation mechanism':'Unknown','Top layer':'Unknown','Bottom layer':'Unknown',
            'Layer-order evidence':'No primary per-sample or verified group-level ordering rule located',
            'Thickness availability':'Unknown; no coating thickness or application mass/area record located',
            'Substrate availability':'Seven silk candidates exist; matching Shell White backing/geometry unverified',
            'Source file':str(FROZEN.relative_to(WORK))+'; '+str(RULES.relative_to(WORK)),
            'Confidence status':'Unknown',
            'Binder ratio A (recorded)':str(rules.loc[a].get('胶水比例（胶：水）','Unknown')),
            'Binder ratio B (recorded)':str(rules.loc[b].get('胶水比例（胶：水）','Unknown')),
            'Pigment/binder ratio A (recorded)':str(rules.loc[a].get('调胶比（颜料：胶）','Unknown')),
            'Pigment/binder ratio B (recorded)':str(rules.loc[b].get('调胶比（颜料：胶）','Unknown')),
            'Nominal combination ratio':'1:1 in project README; mass/volume/optical interpretation unverified',
            'State metadata evidence status':'Verified as recorded in frozen rule table'})
    pd.DataFrame(protocol).to_csv(ROOT/'audit/preparation_protocol_audit.csv',index=False,encoding='utf-8-sig')
    candidates=[]
    w_eval=np.arange(360.,781.)
    curves=[]
    base_table=pd.read_csv(PROJECT/'data_analysis/Lab基底总表.csv',float_precision='round_trip').set_index('Label')
    for label,row in base_table.iterrows():
        paths=sample_candidates(label)
        assert len(paths)==1
        path=paths[0]
        baseline=baseline_for(path)
        w,raw=read_spectrum(path)
        bw,braw=read_spectrum(baseline)
        assert np.array_equal(w,bw)
        assert np.all(braw>0)
        mask=(w>=360)&(w<=780)
        assert np.array_equal(w[mask],w_eval)
        corrected=raw[mask]/braw[mask]
        tab_raw=row[[f'{int(x)}nm_reflectance' for x in w_eval]].to_numpy(float)
        tab_baseline=row[[f'{int(x)}nm_baseline' for x in w_eval]].to_numpy(float)
        candidates.append({'sample_id':label,'raw_file':str(path.relative_to(WORK)),'baseline_file':str(baseline.relative_to(WORK)),
            'raw_sha256':sha(path),'raw_to_existing_table_max_difference':float(np.max(np.abs(raw[mask]-tab_raw))),
            'baseline_to_existing_table_max_difference':float(np.max(np.abs(braw[mask]-tab_baseline))),
            'reflectance_min':float(corrected.min()),'reflectance_max':float(corrected.max()),
            'range_nm':'360–780, 1nm','Shell White backing documented':'Unknown',
            'same measurement geometry as combinations':'Unknown','usable_as_matched_substrate':'Unverified',
            'record_type':'Measured silk candidate; physical preparation matching pending'})
        curves.append(corrected)
    pd.DataFrame(candidates).to_csv(ROOT/'audit/substrate_candidate_audit.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame({'wavelength_nm':w_eval,**{candidates[i]['sample_id']:curve for i,curve in enumerate(curves)}}).to_csv(ROOT/'audit/substrate_candidate_spectra.csv',index=False)
    self_rows=[]
    raw_matches=[]
    all_w=np.arange(200.,801.)
    spectral_columns=[f'{int(w)}nm_reflectance' for w in all_w]
    baseline_columns=[f'{int(w)}nm_baseline' for w in all_w]
    for label,row in mixtures.iterrows():
        a,b=label.split('+')
        if a!=b:
            continue
        original=single.loc[a]
        visible=(all_w>=360)&(all_w<=780)
        single_corrected=original[spectral_columns].to_numpy(float)/original[baseline_columns].to_numpy(float)
        combo_corrected=row[spectral_columns].to_numpy(float)/row[baseline_columns].to_numpy(float)
        single_lab_recomputed=reflectance_to_lab(all_w[visible],single_corrected[visible])
        self_lab_recomputed=reflectance_to_lab(all_w[visible],combo_corrected[visible])
        self_rows.append({'combination_id':label,'state':a,
            'frozen_target_vs_single_de76':float(np.linalg.norm(row[['L','a','b']].to_numpy(float)-original[['L','a','b']].to_numpy(float))),
            'max_raw_spectral_difference_200_800':float(np.abs(row[spectral_columns].to_numpy(float)-original[spectral_columns].to_numpy(float)).max()),
            'max_corrected_spectral_difference_360_780':float(np.abs(combo_corrected[visible]-single_corrected[visible]).max()),
            'single_Lab_recomputation_de76':float(np.linalg.norm(single_lab_recomputed-original[['L','a','b']].to_numpy(float))),
            'self_target_Lab_recomputation_de76':float(np.linalg.norm(self_lab_recomputed-row[['L','a','b']].to_numpy(float))),
            'raw_single_paths':' | '.join(str(p.relative_to(WORK)) for p in sample_candidates(a)),
            'raw_combination_paths':' | '.join(str(p.relative_to(WORK)) for p in sample_candidates(label)),
            'preparation_method':'Unknown','repeat_coating_or_thickness_cause':'Unverified',
            'data_action':'Frozen labels retained'})
        for kind,identifier,frozen_row in [('single',a,original),('self_combination',label,row)]:
            for path in sample_candidates(identifier):
                w,values=read_spectrum(path)
                baseline=baseline_for(path)
                bw,reference=read_spectrum(baseline)
                if not np.array_equal(w,all_w) or not np.array_equal(bw,all_w):
                    continue
                raw_matches.append({'identifier':identifier,'kind':kind,'source':str(path.relative_to(WORK)),
                    'source_batch':path.parent.name,'sha256':sha(path),'baseline_source':str(baseline.relative_to(WORK)),
                    'max_raw_difference_from_frozen':float(np.abs(values-frozen_row[spectral_columns].to_numpy(float)).max()),
                    'max_baseline_difference_from_frozen':float(np.abs(reference-frozen_row[baseline_columns].to_numpy(float)).max())})
    pd.DataFrame(self_rows).to_csv(ROOT/'audit/self_pair_diagnostics.csv',index=False)
    pd.DataFrame(raw_matches).to_csv(ROOT/'audit/raw_self_pair_provenance.csv',index=False)
    # Inventory original document containers; derived analysis figures are not primary protocols.
    file_inventory=[]
    hits=[]
    patterns=['层序','分层','预混','涂布','层厚','背衬','Shell White','layer order','premix','thickness','transmittance']
    roots=[PROJECT/'data',PROJECT/'data_origin',PROJECT/'data_process']
    for root in roots:
        for path in root.rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts:
                continue
            file_inventory.append({'path':str(path.relative_to(WORK)),'extension':path.suffix,'bytes':path.stat().st_size})
            if path.suffix.lower() in ['.md','.txt','.py'] and path.stat().st_size<2000000:
                try:
                    text=path.read_text(encoding='utf-8-sig')
                except UnicodeDecodeError:
                    continue
                for number,line in enumerate(text.splitlines(),1):
                    if any(word.lower() in line.lower() for word in patterns):
                        hits.append({'path':str(path.relative_to(WORK)),'line':number,'text':line[:400],
                                     'assessment':'Search hit; interpreted manually, not automatically a protocol'})
    pd.DataFrame(file_inventory).to_csv(ROOT/'audit/original_material_file_inventory.csv',index=False)
    pd.DataFrame(hits).to_csv(ROOT/'audit/protocol_search_hits.csv',index=False,encoding='utf-8-sig')
    # First-stage numerical results are checked from all five saved prediction sets.
    prior=WORK/'experiments/physical/physical_baseline_km_20261116'
    phase1=[]
    for seed in [0,1,2,3,42]:
        frame=pd.read_csv(prior/f'runs/seed_{seed}/predictions.csv',float_precision='round_trip')
        delta=np.linalg.norm(frame[['pred_L','pred_a','pred_b']].to_numpy()-frame[['true_L','true_a','true_b']].to_numpy(),axis=1)
        np.testing.assert_allclose(delta,frame.de76,atol=1e-10,rtol=0)
        phase1.append({'seed':seed,'n':len(frame),'mean_de76':float(delta.mean()),'mean_de00_saved':float(frame.de00.mean()),
                       **{g+'_n':int((frame.group==g).sum()) for g in ['MM','MN','NN']},
                       **{g+'_de76':float(frame.loc[frame.group==g,'de76'].mean()) for g in ['MM','MN','NN']}})
    pd.DataFrame(phase1).to_csv(ROOT/'audit/phase1_recomputed.csv',index=False)
    info={'frozen_data_sha256':sha(FROZEN),'frozen_rule_sha256':sha(RULES),'single_states':48,'combinations':896,
          'silk_candidates':len(candidates),'substrate_matching_shellwhite_backing_confirmed':False,
          'verified_sample_layer_orders':0,'independent_K_S_records_found':False,'physical_thickness_records_found':False,
          'transmission_records_found':False,'state_binder_metadata_available':True,
          'phase1_mean_de76':phase1[0]['mean_de76'],'identical_self_Lab_count':sum(r['frozen_target_vs_single_de76']==0 for r in self_rows),
          'c5_issue':[r for r in self_rows if r['state']=='C5-1'][0]}
    (ROOT/'audit/csp_audit_summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=True,indent=2))
