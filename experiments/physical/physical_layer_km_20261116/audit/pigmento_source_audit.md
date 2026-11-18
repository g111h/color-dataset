# Pigmento-PaintingAnalysis source audit

Official repository https://github.com/JianchaoTan/Pigmento-PaintingAnalysis. Pinned commit `2d571c141a12ff9fe8e144a68349bc0405724a70`. License `Non-commercial research/use restrictions`.

license.txt restricts KS_helper, KS_helper_autograd, Constant_values and Cross_bilateral_Filter to non-commercial research; other code non-commercial.

| capability | status | source | finding |
| --- | --- | --- | --- |
| Finite-layer (K,S,t,Rg) -> R | Supported | KS_helper_autograd.py:95 | Core executed through documented Python3/NumPy compatibility extraction. |
| K and S data structure | Supported | KS_helper_autograd.py:95; KM_rendering.py:14 | Arrays or scalars; image pigment matrix H is [M,2L], first L columns K, next L columns S. |
| Variable layer thickness | Supported | KS_helper_autograd.py:95; Solve_KM_layer_model_fixed_KS_with_autograd.py:52 | Core h explicit; image layering uses a thickness map. |
| Physical thickness unit calibration | Unverified | KS_helper_autograd.py:95; README.md | h is relative to coefficient scale; no measured micrometer unit supplied. |
| Explicit substrate reflectance | Supported | KS_helper_autograd.py:95; Solve_KM_layer_model_fixed_KS_with_autograd.py:58 | Core r explicit; layer image objective hard-codes initial white background. |
| Native transmittance output | Not supported | KS_helper_autograd.py:95 | Inspected core returns reflectance only. |
| Ordered multilayer computation | Partially supported | Solve_KM_layer_model_fixed_KS_with_autograd.py:59 | Native image loop orders layers over white; adapter composes same core on explicit arbitrary Rg. |
| Mixing separate from layering | Supported | KS_helper_autograd.py:132; Solve_KM_layer_model_fixed_KS_with_autograd.py:67 | Normalized coefficient mixing is distinct from repeated finite-layer calls. |
| Arbitrary spectral grids | Partially supported | KS_helper_autograd.py:95; Constant_Values.py | Core supports arbitrary array length. Original RGB path uses its bundled spectral/color constants. |
| Full reflectance spectrum output | Supported | KS_helper_autograd.py:95 | Core returns complete R array; KM_rendering image wrapper converts it to RGB. |
| Independent supplied K/S parameters | Supported | KS_helper_autograd.py:95; README.md | Forward core accepts supplied K/S. Original inverse pipeline uses/initializes from external pigment parameters. |
| Standalone forward use without image optimization | Partially supported | KS_helper_autograd.py:95; README.md | Python2 source requires compatibility extraction. Only three math functions are executed; no image optimizer or autograd. |
| Upper/lower order exchange changes R | Supported | Solve_KM_layer_model_fixed_KS_with_autograd.py:59 | Measured synthetic max order difference 0.149718. |
| Large optical depth numerical robustness | Not supported | KS_helper_autograd.py:86 | Raw exp(2x) coth returns NaN in the executed large-thickness example. |
| Zero-coefficient analytic limits | Partially supported | KS_helper_autograd.py:95 | Positive clamps approximate zeros; observed deviations about 2.5e-9 to 4.2e-9 on tested limits. |

Only mycoth, equations_in_RealPigments and KM_mixing_multiplepigments are extracted from KS_helper_autograd.py. Python2 print syntax is converted in memory, decorators removed and NumPy supplied instead of the autograd backend. The extracted audit copy preserves attribution and license references. No equation/clamp/exp-coth changes are made. Native layer objective starts on white. The arbitrary-background adapter composes the supplied core, with bottom-to-top ordering stated explicitly.

The paper Eq.1 matches the core finite-layer formula. Eq.2 matches normalized coefficient mixing. Section3.2 uses white background and thickness1 for its image inverse formulation and describes coefficient/thickness scale ambiguity. These image assumptions are recorded separately from the generic core API. [Author-hosted paper](https://cragl.cs.gmu.edu/pigmento/Pigmento-%20Pigment-Based%20Image%20Analysis%20and%20Editing%20%28Jianchao%20Tan%2C%20Stephen%20DiVerdi%2C%20Jingwan%20Lu%2C%20Yotam%20Gingold%29.pdf)
