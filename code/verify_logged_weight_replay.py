"""Recompute all available stress-test client weights from logged values (CPU only).
Validation candidate accuracies are enough because the shared global baseline
cancels for nonflat normalized gains. No raw model or test-prediction replay.
"""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
EPS,FLOOR=1e-12,1e-8
def norm(x):
    return np.ones_like(x) if np.allclose(x.max(),x.min()) else (x-x.min())/(x.max()-x.min()+EPS)
paths=list(root.glob("largest_silo/full/noise_80/seed_*/*/clients.csv"))
assert len(paths)==18
count=ties=0; maxerr=0.0
for p in paths:
    d=pd.read_csv(p); method=p.parent.name; rel=np.full(5,.5)
    for rnd,g in d.groupby("round"):
        g=g.sort_values("client")
        w=g.mix_weight.to_numpy(); n=g["size"].to_numpy()
        assert len(g)==5
        if method in ("qcs_fl","validation_topk"):
            inv=1/(g.candidate_loss.to_numpy()+EPS)
            u=.7*norm(g.candidate_acc.to_numpy())+.3*inv/(inv.sum()+EPS)
            assert np.allclose(u,g.utility)
            if method=="qcs_fl":
                rel=.8*rel+.2*u
                q=.625*norm(u)+.375*norm(rel)
                z=np.maximum(norm(q),FLOOR)
                z=z/(z.max()+EPS)
                assert np.allclose(q,g.qci) and np.allclose(z,g.score)
                ix=np.argsort(z)[::-1][:4]; w2=np.zeros(5)
                w2[ix]=n[ix]*np.maximum(z[ix],FLOOR)**.5
            else:
                z=u; ix=np.argsort(z)[::-1][:4]; w2=np.zeros(5); w2[ix]=n[ix]
            ties+=int(np.sort(z)[0]==np.sort(z)[1])
            w2/=w2.sum()
        else:
            assert method=="fltrust_adapted"
            trust=g.score.to_numpy()
            w2=trust/trust.sum() if trust.sum()>EPS else np.zeros(5)
        assert np.allclose(w2,w)
        maxerr=max(maxerr,np.abs(w2-w).max())
        coef=g.delta_coefficient.to_numpy(); norms=g.delta_norm.to_numpy()
        if method=="fltrust_adapted" and (w>0).any():
            n0=coef[w>0]*norms[w>0]/w[w>0]
            assert np.allclose(n0,n0[0])
        elif method in ("qcs_fl","validation_topk"):
            assert np.allclose(coef,w)
        mag=coef*norms
        mag=mag/mag.sum() if mag.sum()>EPS else np.zeros(5)
        assert np.allclose(mag,g.norm_share)
        count+=1
assert count==360 and ties==0
print("PASS",count,"logged rounds; max weight difference",maxerr,"; boundary ties",ties)
