"""Rebuild a migrated report in a new directory, preserving historical audits."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import os
import sys

PROJECT=Path(__file__).resolve().parents[1]
ENTRIES={
    'baseline':'reports/baseline_expanded_20261116/scripts/build_baseline_tables.py',
    'ablation':'reports/ablation_reproducible_20261116/verify_ablation.py',
    'groupwise':'reports/reviewer02_groupwise_20261117/scripts/evaluate_groupwise.py',
}

def inventory(output):
    """New audit baseline; exclude this output and non-research infrastructure."""
    result={}
    for folder,directories,names in os.walk(PROJECT):
        here=Path(folder)
        directories[:]=[d for d in directories if not d.startswith('.') and d not in
                        {'archive','cache','__pycache__','node_modules'} and (here/d).resolve()!=output]
        for name in names:
            p=here/name
            h=hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
            result[p.relative_to(PROJECT).as_posix()]=h.hexdigest()
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=ENTRIES)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();output=args.output.resolve()
    if output.exists():parser.error('Use a new --output directory. Historical reports/audits are never overwritten.')
    # The analysis modules use repo-relative provenance paths.
    if not output.is_relative_to(PROJECT):parser.error('--output must be inside this repository, e.g. reports/recomputed_baseline')
    path=PROJECT/ENTRIES[args.kind]
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('_csp_report_rebuild',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Bound CPU oversubscription for model reconstruction and inference.
    import torch
    torch.set_num_threads(6)
    if args.kind=='baseline':torch.set_num_interop_threads(6)
    output.mkdir(parents=True)
    os.environ['MPLCONFIGDIR']=str(output/'cache/matplotlib')
    if args.kind=='baseline':
        import protect
        module.OUT=output
        protect.OUT=output
        protect.inventory=lambda:inventory(output)
    else:
        module.ROOT=output
        module.inventory=lambda:inventory(output)
    module.main()
    (output/'REBUILD_COMMAND.txt').write_text(
        f'python -B scripts/rebuild_report.py {args.kind} --output {output.relative_to(PROJECT).as_posix()}\n'
        'Historical audit manifests were not modified. This output has its own protection baseline.\n',encoding='utf-8')
    (output/'README.md').write_text(
        '# Rebuilt report\n\n'+
        (output/'REBUILD_COMMAND.txt').read_text(encoding='utf-8')+
        '\nRun from the repository root, choosing a new output directory each time. '
        'See docs/RUNNING_AND_CHECKS.md. No training was performed.\n',encoding='utf-8')

if __name__=='__main__':main()
