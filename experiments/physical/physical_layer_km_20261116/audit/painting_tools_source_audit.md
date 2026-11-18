# painting_tools source audit

Official repository https://github.com/rubenwiersma/painting_tools. Pinned commit `72f2ced444c1508dfa13ccf5e5d4e25af83fbc38`. License `MIT (code)`.

LICENSE says MIT; setup.py classifier mentions Apache and is inconsistent. README separately assigns linked dataset CC-BY-NC-SA.

| capability | status | source | finding |
| --- | --- | --- | --- |
| Finite-layer (K,S,t,Rg) -> R | Supported | painting_tools/rendering/kubelka_munk.py:7 | Unmodified JAX core executed with explicit nonwhite substrate. |
| K and S data structure | Supported | painting_tools/rendering/kubelka_munk.py:20; painting_tools/painting/paint_layer.py:18 | Core [H,W,L]; mixing measurements [P,L,2]. Painting pigments [P,L,3] include wavelength. |
| Variable layer thickness | Supported | painting_tools/rendering/kubelka_munk.py:7; painting_tools/painting/paint_layer.py:37 | Explicit t and per-layer Haiku t maps; synthetic t varied. |
| Physical thickness unit calibration | Unverified | painting_tools/rendering/kubelka_munk.py:7 | No physical length unit specified; notebook fixes white scattering scale. |
| Explicit substrate reflectance | Supported | painting_tools/rendering/kubelka_munk.py:7; painting_tools/painting/painting.py:60 | Core accepts arbitrary Rg; Painting defaults to ones only when substrate omitted. |
| Native transmittance output | Not supported | painting_tools/rendering/kubelka_munk.py | Inspected forward API returns only backed reflectance. |
| Ordered multilayer computation | Supported | painting_tools/painting/painting.py:73 | Native Painting iterates bottom to top; core recursion executed. Haiku image pipeline not run. |
| Mixing separate from layering | Supported | painting_tools/rendering/kubelka_munk.py:62 | Linear K/S coefficient mixing and ordered application are separate operations; both executed. |
| Arbitrary spectral grids | Partially supported | painting_tools/rendering/kubelka_munk.py:7 | Core accepts arbitrary L but no coordinate validation. Adapter verifies grids; 5-point irregular and 421-point tests passed. |
| Full reflectance spectrum output | Supported | painting_tools/rendering/kubelka_munk.py:7 | Returns all L reflectances before any color conversion. |
| Independent supplied K/S parameters | Supported | painting_tools/rendering/kubelka_munk.py:7; notebooks/02_oilpaint_dataset/02_captured_parameter_estimation.ipynb, cell 3 | Core accepts supplied K/S. Example parameter estimation assumes opaque masstones, known white mixtures and S_white=1. |
| Standalone forward use without image optimization | Partially supported | painting_tools/rendering/kubelka_munk.py:7; painting_tools/__init__.py:1 | Executed unchanged core under private package namespace; normal package import eagerly requires cv2 and other unrelated components. |
| Upper/lower order exchange changes R | Supported | painting_tools/painting/painting.py:73 | Measured synthetic max order difference 0.149720. |
| Large optical depth numerical robustness | Not supported | painting_tools/util/math.py:4 | Raw cosh/sinh implementation returns NaN in the executed large-thickness example. |
| Zero-coefficient analytic limits | Partially supported | painting_tools/rendering/kubelka_munk.py:28 | EPS/zero-b behavior differs materially from pure absorption, pure scattering and transparent limits. |

Direct top-level import was attempted and failed at the eager OpenCV registration import. The adapter loads the unchanged rendering/kubelka_munk.py and util/math.py under a private package namespace. Equations, EPS and coth are unchanged. Haiku, CUDA/image registration and the full optimizer were not installed.

The parameter-estimation notebook cell 3 fixes S_white=1 and estimates pigments using masstone plus known-ratio white mixtures under opaque assumptions. This is a scale convention and calibration procedure for that example. Its oil-paint coefficients were not assigned to CSP states.
