# Extracted for non-commercial research use only.
# Source JianchaoTan/Pigmento-PaintingAnalysis at 2d571c141a12ff9fe8e144a68349bc0405724a70.
# Original license is retained at external/Pigmento-PaintingAnalysis/license.txt.
# Python-2 print syntax converted; decorators removed; NumPy backend supplied.

import numpy as np

def mycoth(x, eps=1e-16):
    x = np.maximum(x, eps)
    ex = np.exp(2 * x)
    return (ex + 1.0) / (ex - 1.0)

def equations_in_RealPigments(K, S, r, h, eps=1e-08, model='normal'):
    K = np.maximum(K, eps)
    S = np.maximum(S, eps)
    a = 1 + K / S
    b = (a ** 2 - 1.0) ** (1 / 2.0)
    if model == 'normal':
        d = mycoth(b * S * h)
        numerator = 1 - r * (a - b * d)
        denumerator = a - r + b * d
        R = numerator / denumerator
    elif model == 'infinite':
        R = a - b
    else:
        print('wrong option!')
    return R

def KM_mixing_multiplepigments(K_vector, S_vector, weights, r=1.0, h=1.0, model='normal'):
    W_sum = weights.sum(axis=1).reshape((-1, 1))
    W_sum = np.maximum(W_sum, 1e-15)
    weights_normalized = np.divide(weights, W_sum)
    nominator = np.dot(weights_normalized, K_vector)
    denominator = np.dot(weights_normalized, S_vector)
    r_array = np.ones(nominator.shape) * r
    R_vector = equations_in_RealPigments(nominator, denominator, r_array, h, model=model)
    return R_vector
