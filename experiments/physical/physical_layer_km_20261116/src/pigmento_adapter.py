"""NumPy-only compatibility extraction of Pigmento's mathematical forward core.

Source: JianchaoTan/Pigmento-PaintingAnalysis, commit
2d571c141a12ff9fe8e144a68349bc0405724a70, KS_helper_autograd.py.
The upstream license restricts this code to non-commercial research use.
See external/Pigmento-PaintingAnalysis/license.txt.
Python-2 print syntax is converted in memory, decorators are removed, and NumPy
replaces the autograd backend. Equations, clamps and exp-based coth stay intact.
"""
import ast
from pathlib import Path
import warnings
import numpy as np
from stable_reference import validate,stack

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'external/Pigmento-PaintingAnalysis/KS_helper_autograd.py'


def load_core():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',DeprecationWarning)
        from lib2to3.refactor import RefactoringTool
    converted=str(RefactoringTool(['lib2to3.fixes.fix_print']).refactor_string(
        SOURCE.read_text(encoding='utf-8')+'\n',str(SOURCE)))
    selected=[]
    names={'mycoth','equations_in_RealPigments','KM_mixing_multiplepigments'}
    for node in ast.parse(converted).body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            node.decorator_list=[]
            selected.append(node)
    assert {node.name for node in selected}==names
    tree=ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[]))
    namespace={'np':np}
    exec(compile(tree,str(SOURCE),'exec'),namespace)
    return namespace,ast.unparse(tree)


CORE,EXTRACTED_SOURCE=load_core()


def reflectance(wavelengths, absorption, scattering, thickness, substrate):
    _,k,s,t,rg=validate(wavelengths,absorption,scattering,thickness,substrate)
    return np.asarray(CORE['equations_in_RealPigments'](k,s,rg,t,model='normal'),dtype=float)


def layers(layers_bottom_to_top, substrate):
    return stack(layers_bottom_to_top,substrate,forward=reflectance)


def mixing(wavelengths, absorptions, scatterings, weights, thickness, substrate):
    weights=np.asarray(weights,dtype=float)
    k,s=np.asarray(absorptions,dtype=float),np.asarray(scatterings,dtype=float)
    if k.shape!=s.shape or k.shape!=(len(weights),len(wavelengths)):
        raise ValueError('Expected coefficient arrays [pigments,wavelengths].')
    if not np.isfinite(weights).all() or np.any(weights<0) or not np.isclose(weights.sum(),1):
        raise ValueError('Explicit nonnegative weights summing to one are required.')
    validate(wavelengths,k[0],s[0],thickness,substrate)
    result=CORE['KM_mixing_multiplepigments'](k,s,weights[None,:],r=np.asarray(substrate),h=thickness,model='normal')
    return np.asarray(result,dtype=float).reshape(-1)
