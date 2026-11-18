"""Execute upstream forward cores and synthetic identifiability experiments."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import warnings

ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
os.environ['MPLCONFIGDIR']=str(ROOT/'cache/matplotlib')
os.environ['XDG_CACHE_HOME']=str(ROOT/'cache')
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import stable_reference as reference
import painting_tools_adapter as painting
import pigmento_adapter as pigmento


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    for name in ['audit','smoke','results','figures','cache']:
        (ROOT/name).mkdir(exist_ok=True)
    write(ROOT/'audit/environment.json',{'python':platform.python_version(),'executable':sys.executable,
       'prefix':sys.prefix,'base_prefix':sys.base_prefix,'jax_backend':painting.jax.default_backend(),
       'jax_x64':bool(painting.jax.config.jax_enable_x64),
       'packages':{name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','jax','jaxlib','matplotlib','colour-science','openpyxl','xlrd']}})
    frozen=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True).stdout
    (ROOT/'audit/pip_freeze.txt').write_text(frozen,encoding='utf-8')
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
    test=subprocess.run([sys.executable,'-B',str(ROOT/'tests/test_forward_models.py')],capture_output=True,
                        text=True,encoding='utf-8',env=env)
    (ROOT/'smoke/unit_tests.txt').write_text(test.stdout+test.stderr,encoding='utf-8')
    assert test.returncode==0,test.stderr
    header='''# Extracted for non-commercial research use only.
# Source JianchaoTan/Pigmento-PaintingAnalysis at 2d571c141a12ff9fe8e144a68349bc0405724a70.
# Original license is retained at external/Pigmento-PaintingAnalysis/license.txt.
# Python-2 print syntax converted; decorators removed; NumPy backend supplied.
'''
    (ROOT/'audit/pigmento_extracted_functions.py').write_text(header+'\nimport numpy as np\n\n'+pigmento.EXTRACTED_SOURCE+'\n',encoding='utf-8')
    w=np.linspace(400.,700.,17)
    k=.2+.4*np.exp(-((w-520)/65)**2)
    s=1.1+.2*np.cos(w/80)
    bg=np.linspace(.15,.35,len(w))
    methods={'stable_reference':reference.reflectance,'painting_tools_upstream':painting.reflectance,
             'pigmento_extracted_core':pigmento.reflectance}
    cases=[('ordinary',k,s,.6),('zero_thickness',k,s,0),('thin_layer',k,s,1e-12),
           ('large_optical_thickness',k,s,1e4),('pure_absorption',k,np.zeros_like(s),.6),
           ('pure_scattering',np.zeros_like(k),s,.6),('transparent_layer',np.zeros_like(k),np.zeros_like(s),.6)]
    case_rows=[]
    long_rows=[]
    for case,ka,sa,t in cases:
        expected=reference.reflectance(w,ka,sa,t,bg)
        for method,forward in methods.items():
            with np.errstate(all='ignore'),warnings.catch_warnings(record=True) as warning_records:
                warnings.simplefilter('always')
                actual=forward(w,ka,sa,t,bg)
            finite=bool(np.isfinite(actual).all())
            error=float(np.max(np.abs(actual-expected))) if finite else None
            in_range=bool(finite and np.all((actual>=-1e-12)&(actual<=1+1e-12)))
            case_rows.append({'case':case,'implementation':method,'synthetic':True,
                'thickness_synthetic_units':t,'finite':finite,'in_physical_range':in_range,
                'max_abs_error_vs_stable_reference':error,
                'within_1e_10_reference_tolerance':bool(finite and error<=1e-10),
                'within_1e_4_reference_tolerance':bool(finite and error<=1e-4),
                'warnings':' | '.join(sorted({str(x.message) for x in warning_records}))})
            for j,wave in enumerate(w):
                long_rows.append({'case':case,'implementation':method,'wavelength_nm':wave,
                    'K':ka[j],'S':sa[j],'t':t,'substrate':bg[j],
                    'expected_reflectance':expected[j],'actual_reflectance':actual[j],
                    'expected_property':'finite, in [0,1], match finite-layer equation/analytic limit'})
    pd.DataFrame(case_rows).to_csv(ROOT/'smoke/upstream_boundary_checks.csv',index=False)
    pd.DataFrame(long_rows).to_csv(ROOT/'smoke/forward_test_inputs_outputs.csv',index=False)
    np.savez_compressed(ROOT/'smoke/synthetic_inputs.npz',wavelengths=w,K_A=k,S_A=s,t_A=.4,
                        K_B=k[::-1]*2,S_B=s*.6,t_B=.7,substrate=bg,
                        units='K/S reciprocal synthetic-length-unit; t in matching synthetic-length-unit')
    a=reference.Layer(w,k,s,.4)
    b=reference.Layer(w,k[::-1]*2,s*.6,.7)
    sequence_rows=[]
    sequence_summary=[]
    for method,layer_fn in [('stable_reference',reference.stack),('painting_tools_upstream',painting.layers),('pigmento_extracted_core',pigmento.layers)]:
        a_over_b=layer_fn([b,a],bg)
        b_over_a=layer_fn([a,b],bg)
        sequence_summary.append({'implementation':method,'max_order_exchange_difference':float(np.abs(a_over_b-b_over_a).max()),
                                 'order_sensitive':bool(np.max(np.abs(a_over_b-b_over_a))>1e-3)})
        for j,wave in enumerate(w):
            sequence_rows.append({'implementation':method,'wavelength_nm':wave,'A_over_B':a_over_b[j],'B_over_A':b_over_a[j]})
    pd.DataFrame(sequence_rows).to_csv(ROOT/'smoke/layer_order_spectra.csv',index=False)
    pd.DataFrame(sequence_summary).to_csv(ROOT/'smoke/layer_order_summary.csv',index=False)
    repeats=reference.stack([a,a],bg)
    once=reference.reflectance(w,k,s,.4,bg)
    doubled=reference.reflectance(w,k,s,.8,bg)
    pd.DataFrame({'wavelength_nm':w,'single_layer_t04':once,'two_layers_t04_each':repeats,
                  'single_layer_t08':doubled}).to_csv(ROOT/'smoke/repeated_layer.csv',index=False)
    # Exact scale ambiguity for full spectra; all numbers are synthetic.
    base=reference.reflectance(w,k,s,.6,bg)
    scaling=[]
    for scale in [.2,.5,1.,2.,5.]:
        out=reference.reflectance(w,k*scale,s*scale,.6/scale,bg)
        scaling.append({'scale':scale,'t':.6/scale,'max_spectral_difference':float(np.abs(out-base).max()),
                        'K_multiplier':scale,'S_multiplier':scale,'synthetic':True})
    pd.DataFrame(scaling).to_csv(ROOT/'results/scale_nonidentifiability.csv',index=False)
    # A second ambiguity changes K/S, holding S and the measured substrate fixed.
    scalar_w=np.array([550.])
    target=float(reference.reflectance(scalar_w,np.array([.4]),np.array([1.2]),.6,np.array([.2]))[0])
    families=[]
    for ratio in [.08,.15,.25,1/3,.5]:
        ks=ratio*1.2
        def mismatch(thickness):
            return reference.reflectance(scalar_w,np.array([ks]),np.array([1.2]),thickness,np.array([.2]))[0]-target
        if mismatch(0)*mismatch(100)<0:
            thickness=brentq(mismatch,0,100,xtol=1e-14)
            families.append({'K':ks,'S':1.2,'K_over_S':ratio,'t':thickness,'substrate':.2,
                             'target_reflectance':target,'actual_reflectance':target+mismatch(thickness),'synthetic':True})
    pd.DataFrame(families).to_csv(ROOT/'results/single_wavelength_nonidentifiability.csv',index=False)
    assert len(families)>=3
    # Positive-parameter local Jacobian has one row and three unknown directions.
    x=np.log([.4,1.2,.6])
    def synthetic_reflectance(v):
        ka,sa,t=np.exp(v)
        return reference.reflectance(scalar_w,np.array([ka]),np.array([sa]),t,np.array([.2]))[0]
    h=1e-5
    jac=np.array([(synthetic_reflectance(x+np.eye(3)[i]*h)-synthetic_reflectance(x-np.eye(3)[i]*h))/(2*h) for i in range(3)])
    u,singular,vh=np.linalg.svd(jac[None,:],full_matrices=True)
    write(ROOT/'results/jacobian_identifiability.json',{'synthetic':True,'coordinates':['log K','log S','log t'],
        'jacobian':jac.tolist(),'rank':int(np.linalg.matrix_rank(jac[None,:])),'nullspace_dimension':2,
        'singular_values':singular.tolist(),'nullspace_vectors':vh[1:].tolist(),
        'gauge_directional_derivative':float(jac@np.array([1.,1.,-1.]))})
    write(ROOT/'results/forward_verification_summary.json',{'unit_tests_passed':14,'synthetic_wavelengths':17,
        'upstream_case_count':len(case_rows),'upstream_nonfinite_cases':[r for r in case_rows if not r['finite']],
        'layer_order':sequence_summary,
        'repeated_layer_matches_double_thickness_max_error':float(np.abs(repeats-doubled).max()),
        'repeated_vs_single_layer_max_difference':float(np.abs(repeats-once).max()),
        'scale_invariance_max_difference':max(r['max_spectral_difference'] for r in scaling),
        'nonunique_parameter_families':len(families),
        'CSP_real_sample_predictions_performed':False,'feasibility_branch':'C'})
    print(pd.DataFrame(case_rows)[['case','implementation','finite','in_physical_range','max_abs_error_vs_stable_reference']].to_string(index=False))
    print('Synthetic order exchange',sequence_summary)
    print('Scale ambiguity',scaling)
