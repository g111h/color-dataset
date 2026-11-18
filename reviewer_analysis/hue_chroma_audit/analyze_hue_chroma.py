"""Measured-data hue/chroma audit; no plots, training, or original-file edits.

Primary statistics use SAVED archived D65/2-degree Lab, not newly converted Lab.
Spectral conversion is an independent provenance check only.
"""
from __future__ import annotations
import argparse,ast,csv,hashlib,io,json,platform,re,shutil,subprocess,sys
from datetime import datetime,timedelta,timezone
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
WORKSPACE=PROJECT.parent
ARCHIVE=WORKSPACE/'color-dataset_reproduce_520_currentcode_olddata'
ARCHIVE_SHA='004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb'
EDGES=np.arange(0.0,362.0,2.0)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def write_csv(p,rows):pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig',float_format='%.17g')


def read_table(p):
    for encoding in ('utf-8-sig','utf-8','gb18030','gbk'):
        try:return pd.read_csv(p,encoding=encoding,float_precision='round_trip')
        except UnicodeDecodeError:continue
    raise RuntimeError(f'Cannot decode {p}')


def protect():
    paths=set()
    for root in (PROJECT,ARCHIVE):
        for sub in ('data','data_process','data_analysis','data_design','data_image','src','scripts','outputs'):
            paths.update(p for p in (root/sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for folder in (PROJECT/'reviewer_analysis').iterdir():
        if folder.is_dir() and folder!=HERE:
            paths.update(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return {p.relative_to(WORKSPACE).as_posix():sha(p) for p in sorted(paths)}


def coordinates(df):
    lab=df[['L','a','b']].to_numpy(np.float64)
    assert np.isfinite(lab).all()
    c=np.sqrt(lab[:,1]**2+lab[:,2]**2)
    h=np.degrees(np.arctan2(lab[:,2],lab[:,1]))%360
    h[c==0]=np.nan
    return lab,c,h


def occupied(h):
    h=np.asarray(h);h=h[np.isfinite(h)]
    counts=np.histogram(h,bins=EDGES)[0]
    assert len(counts)==180 and counts.sum()==len(h)
    np.testing.assert_array_equal(counts,np.bincount(np.floor(h/2).astype(int),minlength=180))
    return counts


def sensitivity(version,c,h):
    rows=[]
    for threshold in (0,5,10,20):
        keep=c>0 if threshold==0 else c>=threshold
        bins=int(np.count_nonzero(occupied(h[keep])))
        rows.append({'data_version':version,'condition':'C_ab > 0' if threshold==0 else f'C_ab >= {threshold}',
                     'retained_samples':int(keep.sum()),'percent_of_896':100*float(keep.sum())/896,
                     'occupied_2deg_bins':bins,'total_bins':180,'hue_angle_occupancy_percent':100*bins/180})
    return rows


def chroma_summary(c):
    result={'n':len(c),'minimum':float(c.min()),'maximum':float(c.max()),'mean':float(c.mean()),
            'median':float(np.median(c)),'q1':float(np.quantile(c,.25,method='linear')),
            'q3':float(np.quantile(c,.75,method='linear')),'exact_zero_count':int(sum(c==0))}
    for t in (5,10,20):result.update({f'lt{t}_count':int(sum(c<t)),f'lt{t}_percent':100*float(sum(c<t))/896})
    return result


def markdown_table(rows):
    lines=['| Chroma condition | Retained n | % of 896 | Occupied 2° bins | Hue-angle occupancy (%) |',
           '|---|---:|---:|---:|---:|']
    lines += [f"| {r['condition']} | {r['retained_samples']} | {r['percent_of_896']:.2f} | {r['occupied_2deg_bins']}/180 | {r['hue_angle_occupancy_percent']:.2f} |" for r in rows]
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-name',default=None)
    a=parser.parse_args()
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=HERE/(a.output_name or f'hue_chroma_{stamp}');out.mkdir(parents=True,exist_ok=False)
    protected=protect();write_json(out/'protected_original_files_sha256.json',protected)
    primary=ARCHIVE/'data/Lab训练总表.csv';current=PROJECT/'data/Lab训练总表.csv'
    manifest_path=PROJECT/'reviewer_analysis/baseline_repro_ciede2000/baseline_seed42_20261108_212808_9af74b/split_manifest.csv'
    assert sha(primary)==ARCHIVE_SHA
    manifest=read_table(manifest_path);ids=manifest.sample_id.tolist()
    assert len(ids)==896 and len(set(ids))==896
    pfull,cfull=read_table(primary),read_table(current)
    selected=[]
    for df in (pfull,cfull):
        assert df.Label.is_unique
        plus=df.Label.astype(str).str.contains('+',regex=False)
        assert set(df.loc[plus,'Label'])==set(ids) and int(plus.sum())==896
        selected.append(df.set_index('Label').loc[ids].reset_index())
    p,c=selected
    assert len(pfull)==len(cfull)==944
    # Reuse the project's original loader only for sample-ID selection, avoiding
    # its float32 cast for the primary color-coordinate statistics.
    sys.path.insert(0,str(PROJECT/'src'))
    from color_mix.data import load_mix_records
    from color_mix.spectrum_lab import reflectance_to_lab
    records,*_=load_mix_records(primary,use_spectrum=False)
    assert set(r.label for r in records)==set(ids)
    lab,pc,ph=coordinates(p);clab,cc,ch=coordinates(c)
    p.set_index('Label',inplace=True);c.set_index('Label',inplace=True)
    # Check all 896 stored D65 rows against their measured, baseline-corrected
    # reflectance using the existing pure conversion function; NEVER overwrite Lab.
    spectral_cols=sorted((float(m.group(1)),col) for col in p.columns if (m:=re.match(r'^(\d+(?:\.\d+)?)nm_reflectance$',col)))
    wavelengths=np.array([x[0] for x in spectral_cols])
    raw=p[[x[1] for x in spectral_cols]].to_numpy(float)
    baseline=p[[x[1].replace('_reflectance','_baseline') for x in spectral_cols]].to_numpy(float)
    assert np.isfinite(raw).all() and np.isfinite(baseline).all() and (baseline!=0).all()
    np.testing.assert_array_equal(raw,c[[x[1] for x in spectral_cols]].to_numpy(float))
    np.testing.assert_array_equal(baseline,c[[x[1].replace('_reflectance','_baseline') for x in spectral_cols]].to_numpy(float))
    proof=[];raw_hashes={}
    raw_dir=PROJECT/'data_origin/数据集——频谱计算器电子表格/训练集/5nm'
    for i,sample in enumerate(ids):
        recomputed=reflectance_to_lab(wavelengths,raw[i]/baseline[i]*100,
                                     illuminant='D65',observer='CIE 1931 2 Degree Standard Observer',smooth=False)
        delta=np.max(np.abs(recomputed-lab[i]));assert delta<1e-8,(sample,delta)
        source=raw_dir/f'{sample}.csv';raw_hashes[source.relative_to(WORKSPACE).as_posix()]=sha(source)
        with source.open(encoding='utf-8-sig',newline='') as f:header=list(islice(csv.reader(f),7))
        assert header[3][4]=='2-Degree' and header[3][5]=='A'
        raw_A=np.array([float(header[3][j]) for j in (11,12,13)])
        np.testing.assert_allclose(raw_A,clab[i],rtol=0,atol=1e-12)
        proof.append({'sample_id':sample,'archive_D65_max_abs_Lab_difference_from_measured_spectrum':float(delta),
                      'current_table_max_abs_Lab_difference_from_source_A_2deg':float(np.max(np.abs(raw_A-clab[i]))),
                      'source_csv':source.relative_to(WORKSPACE).as_posix(),'source_observer':header[3][4],
                      'source_illuminant':header[3][5],'source_D_illuminant_temperature_K':header[4][1]})
        if (i+1)%128==0:print(f'Provenance checked: {i+1}/896',flush=True)
    write_csv(out/'per_sample_provenance_checks.csv',proof)
    write_json(out/'raw_calculator_files_sha256.json',raw_hashes)
    source_script=PROJECT/'data_process/13_sRGB色相与彩度分布总览.py'
    tree=ast.parse(source_script.read_text(encoding='utf-8-sig'))
    # Isolate a pure legacy helper by AST; do not import/execute plotting code.
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='hue_coverage')
    ns={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source_script),'exec'),ns)
    legacy_helper={}
    versions=[];sens=[];summaries={};rounding=[]
    for name,df,cvals,hvals,full in [('archived_D65_2deg',p,pc,ph,pfull),('current_source_A_2deg',c,cc,ch,cfull)]:
        counts=occupied(hvals);summary=chroma_summary(cvals);summaries[name]=summary
        sens.extend(sensitivity(name,cvals,hvals))
        _,full_c,full_h=coordinates(full)
        versions.append({'version':name,'path':str(primary if name.startswith('archived') else current),
                         'sha256':sha(primary if name.startswith('archived') else current),'rows_in_file':len(full),
                         'selected_samples':896,'extra_single_rows_excluded':48,
                         'occupied_bins_all_944':int(sum(occupied(full_h)>0)),
                         'occupied_bins_retained_896':int(sum(counts>0)),
                         'occupancy_896_percent':100*int(sum(counts>0))/180})
        exported=[{'sample_id':s,'L':float(df.loc[s,'L']),'a':float(df.loc[s,'a']),'b':float(df.loc[s,'b']),
                   'C_ab':float(cvals[i]),'h_ab_degrees':None if not np.isfinite(hvals[i]) else float(hvals[i]),
                   'bin_index_0_based':None if not np.isfinite(hvals[i]) else int(np.floor(hvals[i]/2))} for i,s in enumerate(ids)]
        write_csv(out/f'{name}_retained_896_Lab_chroma_hue.csv',exported)
        legacy_helper[name]=list(ns['hue_coverage'](hvals[np.isfinite(hvals)]))
        for method,a_vals,b_vals,decimals in [('stored_float64',df.a.to_numpy(float),df.b.to_numpy(float),None),
                                             ('float32_cast',df.a.to_numpy(np.float32),df.b.to_numpy(np.float32),None),
                                             ('Lab_rounded_2dp',np.round(df.a.to_numpy(float),2),np.round(df.b.to_numpy(float),2),None)]:
            hh=np.degrees(np.arctan2(b_vals,a_vals))%360;hh[(a_vals==0)&(b_vals==0)]=np.nan
            rounding.append({'version':name,'method':method,'occupied_2deg_bins':int(sum(occupied(hh)>0))})
        for digits in (0,1,2):
            hh=np.round(hvals,digits)%360
            rounding.append({'version':name,'method':f'hue_rounded_{digits}dp_then_mod360','occupied_2deg_bins':int(sum(occupied(hh)>0))})
    write_csv(out/'data_version_comparison.csv',versions)
    write_csv(out/'chroma_threshold_sensitivity.csv',sens)
    write_csv(out/'rounding_and_precision_diagnostics.csv',rounding)
    write_json(out/'chroma_distribution.json',summaries)
    bins=[]
    for j in range(180):
        r={'bin_index_0_based':j,'left_deg':2*j,'right_deg':2*j+2}
        for tag,cs,hs in [('D65',pc,ph),('A',cc,ch)]:
            for threshold in (0,5,10,20):
                keep=cs>0 if threshold==0 else cs>=threshold
                r[f'{tag}_count_Cge{threshold}']=int(occupied(hs[keep])[j])
        bins.append(r)
    write_csv(out/'all_180_bins_counts.csv',bins)
    # Track saved SVG annotations and Git data snapshots, including the old A
    # version and the D65 recomputation commit, without changing the repository.
    svg=PROJECT/'data_design/findings_srgb_hue_chroma_distribution.svg'
    svg_annotations=re.findall(r'Hue coverage[^<\n]+',svg.read_text(encoding='utf-8'))
    git_versions=[]
    for rev in ('dd43bb7^','dd43bb7','1db6ded'):
        proc=subprocess.run(['git','-C',str(PROJECT),'show',rev+':data/Lab训练总表.csv'],capture_output=True,check=True)
        df=pd.read_csv(io.BytesIO(proc.stdout),usecols=['Label','L','a','b'],float_precision='round_trip')
        _,_,hh=coordinates(df)
        git_versions.append({'revision':rev,'rows':len(df),'occupied_bins_all_rows':int(sum(occupied(hh)>0)),
                             'first_sample_Lab':[float(df.iloc[0][k]) for k in ['L','a','b']]})
    write_json(out/'legacy_code_and_git_evidence.json',{'original_figure_bin_width_degrees':2,'bins':180,
        'original_figure_rule':'counts > 0; no chroma threshold; all finite-Lab rows, including 48 extra single-pigment input records outside the 896 combination manifest',
        'saved_svg_annotations':svg_annotations,'unused_helper_default_width_degrees':5,
        'unused_helper_rule':'counts >= max(2, ceil(0.004*N)); not called by main or draw_hue_histogram',
        'unused_helper_diagnostic_results':legacy_helper,'git_data_versions':git_versions})
    shutil.copy2(__file__,out/'analysis_driver.py')
    source_paths=[source_script,PROJECT/'data_process/04_训练总表.py',PROJECT/'src/color_mix/spectrum_lab.py',PROJECT/'src/color_mix/data.py']
    for path in source_paths:
        dest=out/'source_snapshot'/path.relative_to(PROJECT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    write_json(out/'provenance.json',{'primary_data':primary.relative_to(WORKSPACE).as_posix(),'primary_data_sha256':sha(primary),
        'current_alternative_data':current.relative_to(WORKSPACE).as_posix(),'current_alternative_sha256':sha(current),
        'retained_ID_manifest':manifest_path.relative_to(WORKSPACE).as_posix(),'ID_manifest_sha256':sha(manifest_path),
        'n':896,'selection':'exact formal manifest sample IDs; matches original load_mix_records IDs',
        'coverage_uses':'saved archived float64 Lab derived from real measured spectra; no predictions or RGB values',
        'D65_provenance_check_max_abs_difference':max(r['archive_D65_max_abs_Lab_difference_from_measured_spectrum'] for r in proof),
        'source_A_provenance_check_max_abs_difference':max(r['current_table_max_abs_Lab_difference_from_source_A_2deg'] for r in proof),
        'spectral_check':'existing reflectance_to_lab, raw/baseline*100, stored 200–800nm grid, D65/CIE1931 2deg, smooth=False; validation only',
        'spectral_grid_nm':[float(wavelengths.min()),float(wavelengths.max()),float(wavelengths[1]-wavelengths[0])],
        'boundary_distance_min_deg_D65':float(np.min(np.minimum(ph%2,2-ph%2))),
        'boundary_distance_min_deg_A':float(np.min(np.minimum(ch%2,2-ch%2))),
        'quantiles':'NumPy linear interpolation','hue_for_C_zero':'undefined and excluded','bin_intervals':'[2k,2k+2), k=0..179; hue modulo360',
        'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
        'source_files_sha256':{q.relative_to(WORKSPACE).as_posix():sha(q) for q in source_paths}})
    (out/'SENSITIVITY_TABLES.md').write_text('# Primary: archived measured-spectrum-derived D65/2° Lab\n\n'+markdown_table(sens[:4])+'\n\n# Secondary: current A/2° table (legacy 91.7%)\n\n'+markdown_table(sens[4:])+'\n',encoding='utf-8')
    changed=[p for p,h in protected.items() if sha(WORKSPACE/p)!=h]
    assert not changed,changed
    assert all(sha(WORKSPACE/p)==h for p,h in raw_hashes.items())
    write_json(out/'verification.json',{'status':'passed','original_files_protected':len(protected),'all_original_files_unchanged':True,
         'raw_calculator_files_verified':896,'primary_D65_spectral_provenance_verified':True,'current_A_rows_verified':True,
         'identical_retained_ID_sets':True,'original_loader_ID_selection_matches':True,'histogram_and_floor_binning_match':True,
         'predictions_used':False,'RGB_used_for_statistics':False,'new_figures_generated':False,'training_or_data_edits':False})
    print('OUTPUT_DIRECTORY='+str(out),flush=True)
    print(json.dumps(summaries,indent=2),flush=True)
    print(markdown_table(sens[:4]),flush=True)


if __name__=='__main__':main()
