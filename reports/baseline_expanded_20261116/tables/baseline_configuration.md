# Baseline configuration

| Model | Input | Prediction strategy | Trainable parameters |
| --- | --- | --- | --- |
| CIELAB mean | Measured single-state CIELAB | Arithmetic mean of the two CIELAB vectors | 0 |
| Optical-only symmetric MLP | CIELAB and reflectance 340–780 nm at 5 nm (92 features per state) | Shared MLP encoder, symmetric mean/absolute-difference/product fusion, CIELAB head | 53315 |
| Asymmetric-concatenation MLP | CIELAB, mesh, dilution, pigment property, 12 pigment-class indicators, reflectance 340–780 nm at 5 nm (107 features per state) | Ordered A/B concatenation (214 inputs), MLP CIELAB prediction | 35971 |
| Simplified single-constant K–M | Measured single-state reflectance 360–780 nm at 1 nm (421 channels) | Fixed equal-weight K–M transform averaging, inverse transform, D65/2° CIELAB conversion | 0 |
| Reflectance mean | Measured single-state reflectance 360–780 nm at 1 nm (421 channels) | Direct equal-weight reflectance averaging, D65/2° CIELAB conversion | 0 |
| CSP-Net | CIELAB, mesh, dilution, pigment property, 12 pigment-class indicators, reflectance 340–780 nm at 5 nm (107 features per state) | Shared residual encoder, symmetric mean/absolute-difference/product fusion, split CIELAB heads | 128067 |

Parameter counts were verified by reconstructing the saved architectures, loading each of the 15 checkpoints strictly, and counting requires_grad parameters. Spectral channel counts describe inputs.
