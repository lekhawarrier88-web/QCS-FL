"""Generate historical primary-run commands from recovered per-run configurations.

Default: dry-run only; no training or file writes.  --index is zero-based.
To train a single specified run, add --execute.  The original historical
runner is preserved; its intermediate test logging and source-version
limitations still apply.  This script does not claim bitwise replication.
"""
import argparse
import ast
import json
from pathlib import Path
import shlex
import subprocess
import sys
import numpy as np

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--data-root',type=Path,default=Path('./medmnist_data'))
    ap.add_argument('--output-root',type=Path,default=Path('./reruns_historical'))
    ap.add_argument('--index',type=int,default=None)
    ap.add_argument('--execute',action='store_true',help='Requires --index. Run exactly one archived configuration.')
    args=ap.parse_args()
    repo=args.repo.resolve()
    raw=repo/'recovered_raw/QCS_FL_OptionB'
    runner=repo/'code/historical_runner.py'
    data=args.data_root.resolve(); out=args.output_root.resolve()
    if out==repo or out.is_relative_to(raw) or out.is_relative_to(repo/'largest_silo') or out.is_relative_to(repo/'recovered_raw'):
        ap.error('Choose a separate output root; never overwrite evidence.')
    tree=ast.parse(runner.read_text())
    # Parse the existing CLI without importing torch, downloading data, or running the trainer.
    const_names={'METHODS','ABLATIONS','DATASET_PRESETS'}
    nodes=[n for n in tree.body if (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in const_names for t in n.targets)) or (isinstance(n,ast.FunctionDef) and n.name in ('build_parser','finalize_args'))]
    env={'argparse':argparse,'np':np,'__doc__':__doc__}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(runner),'exec'),env)
    historical_parser=env['build_parser']()
    actions={a.dest:a for a in historical_parser._actions if a.dest!='help'}
    regimes=['results','results_noisy_1c_50pct','results_noisy_1c_80pct','results_noisy_2c_50pct']
    base_methods=['fedavg','fednova','scaffold','fedavg_ft','fltrust','trimmed_mean','qcs_fl__random_select','qcs_rev_b']
    configs=[]
    for regime in regimes:
        for ds in ('pathmnist','bloodmnist','organamnist'):
            main_seeds=range(5) if regime=='results' else range(5,10)
            prox='fedprox' if regime=='results' and ds=='organamnist' else 'fedprox_mu0.001'
            for stage,seeds,methods in [('main',main_seeds,base_methods+[prox]),('replication',range(10,15),['fedavg','fltrust','qcs_rev_b'])]:
                for seed in seeds:
                    for tag in methods:
                        configs.append((stage,regime,ds,tag,seed))
    assert len(configs)==720
    if args.execute and args.index is None:ap.error('--execute requires a specific --index')
    if args.index is not None and not 0<=args.index<len(configs):ap.error('Invalid index')
    for i,(stage,regime,ds,tag,seed) in enumerate(configs):
        if args.index is not None and i!=args.index:continue
        summary=raw/regime/ds/tag/f'seed_{seed}'/'summary.json'
        s=json.loads(summary.read_text()); cfg=dict(s['hyperparameters'])
        assert cfg['dataset']==ds and int(cfg['seed'])==seed
        cfg.update(tag=tag,data_root=str(data),output_dir=str(out/regime),overwrite=False)
        unknown=set(cfg)-set(actions)
        if unknown:raise ValueError(f'Unknown archived flags in {summary}: {unknown}')
        argv=[]
        for k,v in cfg.items():
            action=actions[k]
            if v is None:continue
            flag=action.option_strings[0]
            if isinstance(action,argparse._StoreTrueAction):
                if v:argv.append(flag)
            else:argv.extend([flag,str(v)])
        parsed=env['finalize_args'](historical_parser.parse_args(argv))
        for k,v in cfg.items():
            if v is not None:assert getattr(parsed,k)==v,(summary,k,v,getattr(parsed,k))
        cmd=[sys.executable,str(runner)]+argv
        print(f'{i:03d} {stage}/{regime}/{ds}/{tag}/seed_{seed}: {shlex.join(cmd)}',flush=True)
        if args.execute:
            dest=out/regime/ds/tag/f'seed_{seed}'
            if dest.exists():
                ap.error(f'Output already exists: {dest}. Choose another output root.')
            subprocess.run(cmd,check=True)
    if not args.execute:print('DRY RUN: no experiments executed.',flush=True)

if __name__=='__main__':main()
