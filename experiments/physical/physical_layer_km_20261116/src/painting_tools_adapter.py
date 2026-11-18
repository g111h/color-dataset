"""Call unmodified painting_tools core at commit 72f2ced444c1508dfa13ccf5e5d4e25af83fbc38.

Upstream code is MIT licensed. This adapter preserves its EPS regularization,
hyperbolic evaluation and boundary behavior. It does not import Haiku image models.
"""
import importlib
import os
from pathlib import Path
import sys
import types
import numpy as np
from stable_reference import validate,stack

ROOT=Path(__file__).resolve().parents[1]
os.environ['JAX_PLATFORMS']='cpu'
os.environ['JAX_COMPILATION_CACHE_DIR']=str(ROOT/'cache/jax')
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
PACKAGE=ROOT/'external/painting_tools/painting_tools'
# Upstream package initializers import OpenCV/registration and Haiku. Load the
# unchanged core files under a private package namespace to avoid that pipeline.
NAMESPACE='_csp_stage2_painting_tools'
for suffix,folder in [('',PACKAGE),('.rendering',PACKAGE/'rendering'),('.util',PACKAGE/'util')]:
    module=types.ModuleType(NAMESPACE+suffix)
    module.__path__=[str(folder)]
    sys.modules[NAMESPACE+suffix]=module
upstream=importlib.import_module(NAMESPACE+'.rendering.kubelka_munk')


def reflectance(wavelengths, absorption, scattering, thickness, substrate, eps=1e-5):
    _,k,s,t,rg=validate(wavelengths,absorption,scattering,thickness,substrate)
    result=upstream.kubelka_munk(jnp.asarray([[t]]),jnp.asarray(k[None,None,:]),
        jnp.asarray(s[None,None,:]),jnp.asarray(rg[None,None,:]),eps=eps)
    return np.asarray(result,dtype=float).reshape(-1)


def layers(layers_bottom_to_top, substrate):
    return stack(layers_bottom_to_top,substrate,forward=reflectance)


def mixing(wavelengths, absorptions, scatterings, weights, thickness, substrate):
    weights=np.asarray(weights,dtype=float)
    k,s=np.asarray(absorptions,dtype=float),np.asarray(scatterings,dtype=float)
    if k.shape!=s.shape or k.shape!=(len(weights),len(wavelengths)):
        raise ValueError('Expected coefficient arrays [pigments,wavelengths].')
    if not np.isfinite(weights).all() or np.any(weights<0) or not np.isclose(weights.sum(),1):
        raise ValueError('Explicit nonnegative weights summing to one are required.')
    measurements=jnp.asarray(np.stack([k,s],axis=-1))
    mixed=np.asarray(upstream.mix_pigments(jnp.asarray(weights[None,None,:]),measurements))[0,0]
    return reflectance(wavelengths,mixed[:,0],mixed[:,1],thickness,substrate)
