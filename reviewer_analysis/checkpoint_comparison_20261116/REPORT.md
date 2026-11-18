# Original versus CPU seed-42 experiment

Full machine-readable evidence is in comparison.json.

- Original frozen checkpoint inference reproduces mean Delta E76 5.199317032. CPU retraining gives 5.712731838.
- Archived training table SHA-256 is 004909459e078b3cd6f3b6d4fe70b5d5d1a565f14e3c1974a13a1b2f00de4bcb. Original checkpoint lacks a historical data-file hash.
- Validation and test each contain identical sets of 134 IDs and identical true Lab values after ID alignment. CSV row ordering differs.
- Target scaler is exactly equal. Encoder differs only in five C11 pigment-formula text fields. Numeric scaler and all other encoder fields are equal. Encoded numeric features are exactly equal for every code with saved Lab and spectrum (count in comparison.json).
- Model configurations are exactly equal. All 38 state tensors have matching names and shapes, totaling 128067 elements. All 38 tensors differ in value.
- Saved training arguments differ only in relocated input/output paths, cuda versus cpu, and split_seed None versus explicit 42. Both effective split seeds and training seeds are 42.
- All top-level color_mix Python sources in the new source snapshot match the archived currentcode_olddata sources by SHA-256. Original actually executed code lacks an immutable historical snapshot/commit.
- Replaying strict validation improvement with min_delta=0.0001 over each saved history reproduces best epochs 69 and 52 and exact checkpoint best-validation scores. Training ends at epochs 149 and 132, respectively, 80 epochs after the best epoch.
- Archived trainer uses AdamW lr0.002/wd0.001, MSE, batch64, max300, gradient clip5, ReduceLROnPlateau factor0.5/patience20. New driver calls this archived training function and wraps evaluation for recording.
- Original environment records device=cuda only. New records Python3.10.9, torch2.13.0+cpu, 6 threads. Original dependency builds, hardware settings and initial RNG states remain unverified.

The pigment formula text differences do not alter the compared numeric encodings. Historical data bytes, actually executed source, and original runtime still have evidence gaps. A unique cause of the retraining discrepancy has not been established.
