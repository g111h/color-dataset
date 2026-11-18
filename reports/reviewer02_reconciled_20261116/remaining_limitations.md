# Remaining limitations

- The original CUDA training environment has incomplete independently verifiable records. Cross-environment retraining differences remain unresolved. All formal results in the new manuscript and reviewer texts use the verified CPU five-seed evaluation.
- Explicit C11–C12 formulation-ratio inputs are absent from the tested 107-feature encoder. State-dependent measured Lab and spectra provide observed preparation information. Recovery of formulation ratios or their isolated effects has not been evaluated. The paper's input description should follow the tested implementation.
- Main SD and t intervals condition on one fixed split and CPU runtime. Held-out/control SD includes partition and training-seed variation. These quantities have different uncertainty scopes.
- Two-held-out-input test subsets contain 12–18 samples, including six held-state self-pairs per run. Tail estimates and comparisons have limited precision.
- Repeated partitions share test combinations. Paired differences are descriptive and do not establish statistical significance. Matched counts leave differences in material composition and test identities.
- Fresh initialization in held-out runs is supported by the preserved runner and trainer call sequence. Held-out initial parameter hashes and pre-training RNG snapshots were not saved, so this aspect cannot be retrospectively verified from such artifacts. Saved normalization parameters were independently refitted and verified exactly.
- A full manuscript was not available. Exact Abstract/Methods/Discussion line-by-line checks remain pending the source text. Local suggestion fragments and the user-supplied results paragraph were inspected.
