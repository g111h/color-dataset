# Open-source model comparison

| repository | capability | status | source | finding |
| --- | --- | --- | --- | --- |
| painting_tools | Finite-layer (K,S,t,Rg) -> R | Supported | painting_tools/rendering/kubelka_munk.py:7 | Unmodified JAX core executed with explicit nonwhite substrate. |
| Pigmento-PaintingAnalysis | Finite-layer (K,S,t,Rg) -> R | Supported | KS_helper_autograd.py:95 | Core executed through documented Python3/NumPy compatibility extraction. |
| painting_tools | K and S data structure | Supported | painting_tools/rendering/kubelka_munk.py:20; painting_tools/painting/paint_layer.py:18 | Core [H,W,L]; mixing measurements [P,L,2]. Painting pigments [P,L,3] include wavelength. |
| Pigmento-PaintingAnalysis | K and S data structure | Supported | KS_helper_autograd.py:95; KM_rendering.py:14 | Arrays or scalars; image pigment matrix H is [M,2L], first L columns K, next L columns S. |
| painting_tools | Variable layer thickness | Supported | painting_tools/rendering/kubelka_munk.py:7; painting_tools/painting/paint_layer.py:37 | Explicit t and per-layer Haiku t maps; synthetic t varied. |
| Pigmento-PaintingAnalysis | Variable layer thickness | Supported | KS_helper_autograd.py:95; Solve_KM_layer_model_fixed_KS_with_autograd.py:52 | Core h explicit; image layering uses a thickness map. |
| painting_tools | Physical thickness unit calibration | Unverified | painting_tools/rendering/kubelka_munk.py:7 | No physical length unit specified; notebook fixes white scattering scale. |
| Pigmento-PaintingAnalysis | Physical thickness unit calibration | Unverified | KS_helper_autograd.py:95; README.md | h is relative to coefficient scale; no measured micrometer unit supplied. |
| painting_tools | Explicit substrate reflectance | Supported | painting_tools/rendering/kubelka_munk.py:7; painting_tools/painting/painting.py:60 | Core accepts arbitrary Rg; Painting defaults to ones only when substrate omitted. |
| Pigmento-PaintingAnalysis | Explicit substrate reflectance | Supported | KS_helper_autograd.py:95; Solve_KM_layer_model_fixed_KS_with_autograd.py:58 | Core r explicit; layer image objective hard-codes initial white background. |
| painting_tools | Native transmittance output | Not supported | painting_tools/rendering/kubelka_munk.py | Inspected forward API returns only backed reflectance. |
| Pigmento-PaintingAnalysis | Native transmittance output | Not supported | KS_helper_autograd.py:95 | Inspected core returns reflectance only. |
| painting_tools | Ordered multilayer computation | Supported | painting_tools/painting/painting.py:73 | Native Painting iterates bottom to top; core recursion executed. Haiku image pipeline not run. |
| Pigmento-PaintingAnalysis | Ordered multilayer computation | Partially supported | Solve_KM_layer_model_fixed_KS_with_autograd.py:59 | Native image loop orders layers over white; adapter composes same core on explicit arbitrary Rg. |
| painting_tools | Mixing separate from layering | Supported | painting_tools/rendering/kubelka_munk.py:62 | Linear K/S coefficient mixing and ordered application are separate operations; both executed. |
| Pigmento-PaintingAnalysis | Mixing separate from layering | Supported | KS_helper_autograd.py:132; Solve_KM_layer_model_fixed_KS_with_autograd.py:67 | Normalized coefficient mixing is distinct from repeated finite-layer calls. |
| painting_tools | Arbitrary spectral grids | Partially supported | painting_tools/rendering/kubelka_munk.py:7 | Core accepts arbitrary L but no coordinate validation. Adapter verifies grids; 5-point irregular and 421-point tests passed. |
| Pigmento-PaintingAnalysis | Arbitrary spectral grids | Partially supported | KS_helper_autograd.py:95; Constant_Values.py | Core supports arbitrary array length. Original RGB path uses its bundled spectral/color constants. |
| painting_tools | Full reflectance spectrum output | Supported | painting_tools/rendering/kubelka_munk.py:7 | Returns all L reflectances before any color conversion. |
| Pigmento-PaintingAnalysis | Full reflectance spectrum output | Supported | KS_helper_autograd.py:95 | Core returns complete R array; KM_rendering image wrapper converts it to RGB. |
| painting_tools | Independent supplied K/S parameters | Supported | painting_tools/rendering/kubelka_munk.py:7; notebooks/02_oilpaint_dataset/02_captured_parameter_estimation.ipynb, cell 3 | Core accepts supplied K/S. Example parameter estimation assumes opaque masstones, known white mixtures and S_white=1. |
| Pigmento-PaintingAnalysis | Independent supplied K/S parameters | Supported | KS_helper_autograd.py:95; README.md | Forward core accepts supplied K/S. Original inverse pipeline uses/initializes from external pigment parameters. |
| painting_tools | Standalone forward use without image optimization | Partially supported | painting_tools/rendering/kubelka_munk.py:7; painting_tools/__init__.py:1 | Executed unchanged core under private package namespace; normal package import eagerly requires cv2 and other unrelated components. |
| Pigmento-PaintingAnalysis | Standalone forward use without image optimization | Partially supported | KS_helper_autograd.py:95; README.md | Python2 source requires compatibility extraction. Only three math functions are executed; no image optimizer or autograd. |
| painting_tools | Upper/lower order exchange changes R | Supported | painting_tools/painting/painting.py:73 | Measured synthetic max order difference 0.149720. |
| Pigmento-PaintingAnalysis | Upper/lower order exchange changes R | Supported | Solve_KM_layer_model_fixed_KS_with_autograd.py:59 | Measured synthetic max order difference 0.149718. |
| painting_tools | Large optical depth numerical robustness | Not supported | painting_tools/util/math.py:4 | Raw cosh/sinh implementation returns NaN in the executed large-thickness example. |
| Pigmento-PaintingAnalysis | Large optical depth numerical robustness | Not supported | KS_helper_autograd.py:86 | Raw exp(2x) coth returns NaN in the executed large-thickness example. |
| painting_tools | Zero-coefficient analytic limits | Partially supported | painting_tools/rendering/kubelka_munk.py:28 | EPS/zero-b behavior differs materially from pure absorption, pure scattering and transparent limits. |
| Pigmento-PaintingAnalysis | Zero-coefficient analytic limits | Partially supported | KS_helper_autograd.py:95 | Positive clamps approximate zeros; observed deviations about 2.5e-9 to 4.2e-9 on tested limits. |

For a future CSP adapter, painting_tools offers the clearer modular interface and MIT code license. Both mathematical cores can model ordered layers when calibrated inputs are supplied. Both raw implementations need numerical treatment at extreme optical depth. The new stable reference provides an independently checked mathematical implementation, and carries no calibrated CSP parameters.
