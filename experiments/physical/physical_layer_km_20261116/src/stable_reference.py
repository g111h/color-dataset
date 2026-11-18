"""Stable two-flux finite-layer equations used as an independent reference.

K and S use reciprocal length units and thickness uses the matching length unit.
All examples in this stage use explicitly synthetic units and parameters.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Layer:
    wavelengths: np.ndarray
    absorption: np.ndarray
    scattering: np.ndarray
    thickness: float


def validate(wavelengths, absorption, scattering, thickness, substrate):
    w,k,s,r = [np.asarray(x,dtype=float) for x in (wavelengths,absorption,scattering,substrate)]
    if w.ndim!=1 or len(w)<1 or not np.isfinite(w).all() or np.any(np.diff(w)<=0):
        raise ValueError('Wavelengths must be finite, unique and strictly increasing.')
    if any(x.shape!=w.shape for x in [k,s,r]):
        raise ValueError('All coefficient and substrate arrays must match the wavelength grid.')
    if not all(np.isfinite(x).all() for x in [k,s,r]) or np.any(k<0) or np.any(s<0):
        raise ValueError('K and S must be finite and nonnegative.')
    if np.any((r<0)|(r>1)) or not np.isfinite(thickness) or thickness<0:
        raise ValueError('Substrate must be in [0,1] and thickness finite and nonnegative.')
    return w,k,s,float(thickness),r


def layer_rt(wavelengths, absorption, scattering, thickness):
    _,k,s,t,_ = validate(wavelengths,absorption,scattering,thickness,np.zeros_like(wavelengths,dtype=float))
    alpha=np.sqrt(k)*np.sqrt(k+2*s)
    u=alpha*t
    q=np.full_like(alpha,t)
    np.divide(np.tanh(u),alpha,out=q,where=alpha!=0)
    denominator=1+(k+s)*q
    reflectance=s*q/denominator
    # Stable sech avoids overflow of cosh at large optical thickness.
    decay=np.exp(-u)
    transmittance=(2*decay/(1+decay*decay))/denominator
    return reflectance,transmittance


def reflectance(wavelengths, absorption, scattering, thickness, substrate):
    w,k,s,t,rg = validate(wavelengths,absorption,scattering,thickness,substrate)
    if t==0:
        return rg.copy()
    r,transmission=layer_rt(w,k,s,t)
    denominator=1-r*rg
    result=r+np.square(transmission)*rg/denominator
    if not np.isfinite(result).all() or np.any(result < -1e-12) or np.any(result > 1+1e-12):
        raise ArithmeticError('Finite-layer result outside physical numerical tolerance.')
    return result


def stack(layers_bottom_to_top, substrate, forward=reflectance):
    if not layers_bottom_to_top:
        raise ValueError('Supply at least one explicit layer.')
    w=layers_bottom_to_top[0].wavelengths
    current=np.asarray(substrate,dtype=float)
    for layer in layers_bottom_to_top:
        if not np.array_equal(w,layer.wavelengths):
            raise ValueError('Layer wavelength grids differ; no implicit resampling is performed.')
        current=forward(w,layer.absorption,layer.scattering,layer.thickness,current)
    return current
