"""Generate concise manuscript/reviewer text from verified saved seed summaries."""
import argparse
import csv
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run_dir",type=Path)
    out=parser.parse_args().run_dir
    with (out/"mean_sd_summary.csv").open(encoding="utf-8-sig") as f:
        rows={(r["model"],r["metric"]):r for r in csv.DictReader(f)}
    def value(model,metric):
        r=rows[model,metric]
        return f"{float(r['mean']):.3f} ± {float(r['sample_sd']):.3f}"
    def interval(metric):
        r=rows['cspnet',metric]
        return f"[{float(r['ci95_low']):.3f}, {float(r['ci95_high']):.3f}]"
    with (out/"seed42_vs_previous_results.csv").open(encoding="utf-8-sig") as f:
        differences={r['model']:r for r in csv.DictReader(f)
                     if r['reference']=='old_formal_original_float32_aggregation' and r['metric']=='delta_e76_mean'}
    def previous(model):
        return f"{float(differences[model]['old_value']):.4f}"
    def new(model):
        return f"{float(differences[model]['new_seed42_value']):.4f}"
    results=(f"Across seeds, test mean $\\Delta E_{{ab}}^{{*}}$ was {value('cspnet','de76_mean')} for CSP-Net, "
             f"{value('optical_only_symmetric_mlp','de76_mean')} for the optical-only symmetric MLP, and "
             f"{value('non_symmetric_concat_mlp','de76_mean')} for the asymmetric-concatenation MLP "
             f"(mean ± sample SD). The corresponding mean $\\Delta E_{{00}}$ values were "
             f"{value('cspnet','de00_mean')}, {value('optical_only_symmetric_mlp','de00_mean')} and "
             f"{value('non_symmetric_concat_mlp','de00_mean')}, respectively.")
    intervals=("Approximate 95% Student t confidence intervals for the CSP-Net seed means were "
               f"{interval('de76_mean')} for $\\Delta E_{{ab}}^{{*}}$ and {interval('de00_mean')} for $\\Delta E_{{00}}$ "
               "($n=5$, $df=4$).")
    methods=("To quantify variability due to training randomness, each trainable model was independently retrained "
             "with five seeds (0, 1, 2, 3 and 42), using the archived data and a fixed training/validation/test "
             "partition of 628/134/134 combinations (split seed 42). The original architectures and training "
             "settings were retained, and the random-number generators were reset before each model initialization. "
             "All supplementary runs used the same CPU environment. Checkpoints were selected exclusively by "
             "validation mean CIE 1976 color difference.")
    scope=("The parameter-free CIELAB-mean predictor was evaluated once. These statistics describe training-seed "
           "variability conditional on one fixed partition and runtime; they do not quantify test-sample or "
           "data-partition uncertainty. The supplementary CPU results are reported separately from the original "
           "single-run experiment.")
    (out/"SECTION_4_2_ADDITION_EN.md").write_text(methods+"\n\n"+results+" "+intervals+"\n\n"+scope+"\n",encoding="utf-8")
    response=("We thank the reviewer for requesting an assessment of variability. Our audit found earlier CSP-Net "
              "seed sweeps with changing partitions and a fixed-partition sweep with a different hidden width; "
              "the learned baselines had only seed-42 records. We therefore added 15 independent trainings "
              "using five seeds per model, with the archived dataset, fixed split seed 42 and unchanged model "
              "definitions, optimization and validation-based checkpoint selection. Test results and CIEDE2000 "
              "were not used for selection.\n\n"+results+" "+intervals+"\n\n"
              "Each of the nine test metrics was first calculated separately for each training seed. We report "
              "their mean, sample SD (ddof=1) and approximate t intervals (df=4), without pooling the 134 test "
              "cases as independent training repetitions. The original baseline entry point seeded once before "
              "sequential model training; we now reset each model independently. For seed 42, optical-only "
              f"gave a mean ΔE76 of {new('optical_only_symmetric_mlp')} versus {previous('optical_only_symmetric_mlp')} previously, "
              f"whereas concatenation changed from {previous('non_symmetric_concat_mlp')} to {new('non_symmetric_concat_mlp')}. "
              f"The newly trained CPU CSP-Net gave {new('cspnet')} versus {previous('cspnet')} in the original experiment, whose checkpoint "
              "recorded CUDA. These differences are tabulated separately and are not attributed solely to seed "
              "control. All original results are preserved.\n\n"
              "Configurations, weights, RNG states, sample IDs, true/predicted Lab and data hashes are archived. "
              "This analysis quantifies training randomness on one fixed split, not split variability; "
              "no claim of statistical significance or superiority on every metric is made.")
    (out/"REVIEWER_02_RESPONSE_EN.md").write_text(response+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
