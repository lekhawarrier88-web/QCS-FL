"""CPU-only static/source-function replay of final QCS-FL release.
No imports of training scripts (Colab top-level setup has side effects).
No new model training, no inference on the official test split.
"""
import ast, csv, json, math, hashlib
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import pandas as pd
import scipy.stats as stats
import argparse

parser=argparse.ArgumentParser()
parser.add_argument("repo",type=Path)
args=parser.parse_args()
root=args.repo.resolve()
N,K,EPS,FLOOR=5,4,1e-12,1e-8
def extract(path, names, context):
    tree=ast.parse(path.read_text(),str(path))
    nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert set(n.name for n in nodes)==set(names)
    ns=dict(context)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns
paths=[root/'code/matched_colab_cell.py',root/'largest_silo/experiment_cell.py']
impl=[extract(p,['norm01','qcs_weights','select_size'],globals()) for p in paths]
hist=extract(root/'code/historical_runner.py',['normalize01','inverse_loss_share','qci_weights','qcs_round','fednova_weights'],globals())
assert (root/'code/historical_runner.py').read_bytes()==(root/'recovered_raw/QCS_FL_OptionB/qcs_fl_experiments.py').read_bytes()
assert (root/'code/historical_analysis.py').read_bytes()==(root/'recovered_raw/QCS_FL_OptionB/analyze_results.py').read_bytes()
for p in sorted(root.rglob('*.py')):
    ast.parse(p.read_text(),str(p))
print("PASS all Python source parses and recovered historical runner/analysis hashes match")
counts=Counter(); errs=Counter(); maxabs=Counter()
def close(a,b,tag,strict=True):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if a.shape!=b.shape or not np.allclose(a,b,rtol=1e-9,atol=1e-10,equal_nan=True):
        errs[tag]+=1
        if strict and a.shape==b.shape:
            print("MISMATCH",tag,loc, np.max(np.abs(a-b)))
        return False
    if a.size and np.isfinite(a-b).any(): maxabs[tag]=max(maxabs[tag],float(np.nanmax(np.abs(a-b))))
    return True
# replay matched code functions and alternative branches against logged outputs.
for i,folder in enumerate([root/'recovered_raw/QCS_FL_FINAL_MATCHED_20261218/full',root/'largest_silo/full']):
    f=impl[i]
    for p in sorted(folder.rglob('clients.csv')):
        method=p.parent.name; rel=np.full(N,.5)
        st=json.loads((p.parent/'summary.json').read_text()); part=json.loads((p.parent/'partition.json').read_text())
        digest=hashlib.sha256(json.dumps(part,sort_keys=True).encode()).hexdigest()
        assert digest==st['partition_hash']
        a=np.array([z for s in part['parts'] for z in s]); assert np.array_equal(np.sort(a),np.arange(len(a)))
        assert [len(s) for s in part['parts']]==part['sizes']
        si=np.asarray(part['score_idx']);mi=np.asarray(part['monitor_idx'])
        assert len(si)==500 and np.array_equal(np.sort(np.concatenate([si,mi])),np.arange(len(si)+len(mi)))
        if part['bad']>=0:
            assert set(part['flipped_indices']).issubset(part['parts'][part['bad']])
            assert len(set(part['flipped_indices']))==len(part['flipped_indices'])
            if i==1: assert part['bad']==int(np.argmax(part['sizes']))
        else: assert len(part['flipped_indices'])==0
        d=pd.read_csv(p)
        for r,g in d.groupby("round"):
            loc=(p.relative_to(root),r);g=g.sort_values("client")
            n=g['size'].to_numpy(); score=g.score.to_numpy(); w=g.mix_weight.to_numpy(); coef=g.delta_coefficient.to_numpy(); norms=g.delta_norm.to_numpy()
            assert np.isfinite(coef).all() and np.isfinite(norms).all() and (coef>=0).all() and (norms>=0).all()
            if method=='qcs_fl':
                # All candidate gains differ by a single global-baseline constant.
                # BloodMNIST score accuracy is quantized at 1/500, so near-flat
                # min/max behavior matches except exact equality (handled by code).
                w2,rel,u,q,z=f['qcs_weights'](g.candidate_acc.to_numpy(),g.candidate_loss.to_numpy(),n,rel)
                close(g.utility,u,'matched.utility');close(g.qci,q,'matched.qci');close(score,z,'matched.score')
                close(coef,w2,'matched.coefficient')
            elif method=='validation_topk':
                inv=1/(g.candidate_loss.to_numpy()+EPS)
                u=.7*f['norm01'](g.candidate_acc.to_numpy())+.3*inv/(inv.sum()+EPS)
                close(u,g.utility,'matched.topk.utility')
                w2=f['select_size'](u,n);close(coef,w2,'matched.coefficient')
            elif method=='zeno_adapted':
                # global baseline loss is common, so only ordering needed
                z=-g.candidate_loss.to_numpy()-5e-4*norms**2
                w2=np.zeros(N);w2[np.argsort(z)[::-1][:K]]=1/K
                close(coef,w2,'matched.coefficient')
                close(score-z,np.ones(N)*(score-z)[0],'matched.zeno.shared_baseline')
            elif method=='fltrust_adapted':
                assert (score>=0).all() and (score<1+1e-6).all()
                w2=score/score.sum() if score.sum()>EPS else np.zeros(N)
                active=w2>0
                if active.any():
                    rootnorm=coef[active]*norms[active]/w2[active]
                    close(rootnorm,np.full(len(rootnorm),rootnorm[0]),'matched.fltrust.root_norm')
                    close(coef,np.divide(w2*rootnorm[0],norms,out=np.zeros_like(norms),where=norms>EPS),'matched.coefficient')
                else:close(coef,np.zeros(N),'matched.coefficient')
            else:
                assert method in ('fedavg','fedavg_ft'); w2=n/n.sum();close(coef,w2,'matched.coefficient')
            close(w,w2,'matched.mix_weight')
            close(g.admitted,(w2>0).astype(int),'matched.admitted')
            mag=coef*norms; share=mag/mag.sum() if mag.sum()>EPS else np.zeros(N)
            close(g.norm_share,share,'matched.magnitude_share')
            counts['matched.rounds']+=1; counts['matched.'+method]+=1
        counts['matched.runs']+=1
# Main and replication historical QCS-FL runs, including development qcs_rev_b
for p in sorted((root/'recovered_raw/QCS_FL_OptionB').glob('results*/**/qcs_rev_b/seed_*/summary.json')):
    st=json.loads(p.read_text()); hp=SimpleNamespace(**st['hyperparameters'])
    primary=(p.parents[3].name=='results' and st['seed']<5) or (st['seed']>=5)
    if not primary: continue
    d=pd.read_csv(p.parent/'client_round_metrics.csv')
    rng=np.random.default_rng(st['seed'])
    qstate={'reliability':np.full(hp.n_clients,hp.R0), 'reward':np.ones(hp.n_clients),'counts':np.zeros(hp.n_clients,dtype=int)}
    for r,g in d.groupby('round'):
        loc=(p.relative_to(root),r);g=g.sort_values('client')
        active=g.client[g.active.astype(bool)].to_numpy()
        a,chosen,log=hist['qcs_round'](qstate,g.gain.to_numpy(),g.cand_loss.to_numpy(),g.entropy.to_numpy(),g.shard_size.to_numpy(),active,hp,rng)
        assert len(chosen)==4 and np.isclose(a.sum(),1.) and (a>=0).all()
        for field in ['gain_hat','loss_share','utility','reliability','qci','qci_norm','reward','adjusted','prob','weight']:
            close(g[field],log[field],'historical.'+field)
        close(g.selected,np.isin(g.client,chosen).astype(int),'historical.selected')
        close(g.selection_count,qstate['counts'],'historical.selection_count')
        counts['historical.rounds']+=1
    counts['historical.runs']+=1
# independent validation of true code math: compare historical frozen QCS implementation to matched one
rng=np.random.default_rng(20261221)
for t in range(1000):
    g=rng.normal(0,.15,N) if t%3 else np.zeros(N)
    loss=rng.uniform(.01,4,N) if t%4 else np.ones(N)
    sizes=rng.integers(10,5000,N)
    rel=rng.uniform(0,1,N)
    state={'reliability':rel.copy(),'reward':np.ones(N),'counts':np.zeros(N,dtype=int)}
    hp=SimpleNamespace(min_selected_clients=2,selection_fraction=.8,lambda_g=.7,beta_R=.8,
                     omega_u=.625,omega_r=.375,omega_d=0.,ablation='full',smoothing='off',
                     qcs_fairness_boost=0.,qcs_exploration=0.,selection_mode='topk',gamma_a=.5)
    loc=('synthetic',t)
    a,sel,log=hist['qcs_round'](state,g,loss,np.zeros(N),sizes,np.arange(N),hp,rng)
    b,r,u,q,z=impl[0]['qcs_weights'](g,loss,sizes,rel)
    close(a,b,'cross_version.weights')
    close(log['utility'],u,'cross_version.utility')
    close(log['reliability'],r,'cross_version.reliability')
    close(log['qci'],q,'cross_version.qci')
    close(log['reward'],z,'cross_version.score')
    counts['synthetic']+=1
print('COUNTS',dict(counts))
print('MISMATCH COUNTS',dict(errs))
print('MAX ABS DIFFERENCES',dict(maxabs))
assert not errs,errs
# Baseline logs for the 540 main + 180 replication runs, including historical QCS-FL:
# Check only quantities actually recorded; trimmed mean's logged 1/N is a
# placeholder, and historical FLTrust lacks root/update tensors for replay.
dirs=['results','results_noisy_1c_50pct','results_noisy_1c_80pct','results_noisy_2c_50pct']
tags=['fedavg','fednova','scaffold','fedavg_ft','fltrust','trimmed_mean','qcs_fl__random_select','qcs_rev_b']
for regime in dirs:
    for dataset in ('pathmnist','bloodmnist','organamnist'):
        main=range(5) if regime=='results' else range(5,10)
        prox='fedprox' if regime=='results' and dataset=='organamnist' else 'fedprox_mu0.001'
        for stage,seeds,methods in [('main',main,tags+[prox]),('replication',range(10,15),['fedavg','fltrust','qcs_rev_b'])]:
            for seed in seeds:
                for method in methods:
                    f=root/'recovered_raw/QCS_FL_OptionB'/regime/dataset/method/f'seed_{seed}'/'client_round_metrics.csv'
                    d=pd.read_csv(f); assert len(d)==100
                    for r,g in d.groupby('round'):
                        loc=(f.relative_to(root),r)
                        g=g.sort_values('client')
                        n=g.shard_size.to_numpy(); w=g.weight.to_numpy(); active=g.active.to_numpy().astype(bool); selected=g.selected.to_numpy().astype(bool); steps=g.local_steps.to_numpy()
                        assert active.all() and np.isfinite(w).all() and (w>=0).all()
                        if method in ['fedavg','fedprox','fedprox_mu0.001','scaffold','fedavg_ft']:
                            close(w,n/n.sum(),'baseline.size_weights')
                        elif method=='fednova':
                            expected,_=hist['fednova_weights'](n,steps,np.where(active)[0]);close(w,expected,'baseline.fednova')
                        elif method=='qcs_fl__random_select':
                            assert selected.sum()==4
                            a=n*selected;close(w,a/a.sum(),'baseline.random_size_weights')
                        elif method=='trimmed_mean':
                            close(w,np.full(N,1/N),'baseline.trimmed_mean_placeholder')
                        elif method=='fltrust':
                            # The old log 'selected' flags all active candidates,
                            # not positive trust. No raw norm tensors retained.
                            counts['baseline.fltrust_selected_zero_weight_rows']+=int((selected&(w==0)).sum())
                            if 'trust' in g.columns and g.trust.notna().all():
                                tr=g.trust.to_numpy()
                                assert (tr>=0).all() and (tr<1+1e-6).all()
                                close(w>0,tr>0,'baseline.fltrust_positive_support')
                                counts['baseline.fltrust_trust_logged_rounds']+=1
                            else: counts['baseline.fltrust_trust_missing_rounds']+=1
                        counts['baseline_rounds.'+method]+=1
                    counts['historical_primary.runs']+=1
print('BASELINE COUNTS',dict((k,v) for k,v in counts.items() if k.startswith(('baseline','historical_primary'))))
print('BASELINE MISMATCH COUNTS',dict(errs))
assert not errs,errs
