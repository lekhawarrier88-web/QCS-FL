"""GPU-free implementation and identity checks (not a convergence proof)."""
import ast,itertools
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
N,K=5,4
EPS,FLOOR=1e-12,1e-8
rng=np.random.default_rng(20261220)
def get_implementation(file):
    tree=ast.parse(file.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('norm01','qcs_weights')]
    assert len(nodes)==2
    ns=dict(np=np,EPS=EPS,FLOOR=FLOOR,N=N,K=K)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(file),'exec'),ns)
    return ns['qcs_weights']
def mm(x):
    mn,mx=min(x),max(x)
    if abs(mx-mn)<=1e-8+1e-5*abs(mn):return np.ones_like(x)
    return (x-mn)/(mx-mn+EPS)
def formula(g,loss,n,prev):
    inv=1/(loss+EPS)
    u=.7*mm(g)+.3*inv/(sum(inv)+EPS)
    rel=.8*prev+.2*u
    q=.625*mm(u)+.375*mm(rel)
    v=np.maximum(mm(q),FLOOR)
    z=v/(max(v)+EPS)
    sel=np.argsort(z)[::-1][:K]
    v=np.maximum(z,FLOOR)
    a=np.zeros(N)
    a[sel]=n[sel]*v[sel]**.5
    return a/a.sum(),rel,u,q,z
impl=[get_implementation(f) for f in (root/'code/matched_colab_cell.py',root/'largest_silo/experiment_cell.py')]
for t in range(1000):
    g=rng.normal(size=N) if t%4 else np.zeros(N)
    loss=rng.uniform(.0001,4,N); n=rng.integers(10,4000,N); prev=rng.uniform(0,1,N)
    expected=formula(g,loss,n,prev)
    for fn in impl:
        got=fn(g,loss,n,prev)
        for a,b in zip(got,expected): assert np.allclose(a,b,rtol=1e-12,atol=1e-12)
        a,rel,u,q,z=got; assert np.all(a>=0) and np.isclose(sum(a),1) and np.count_nonzero(a)==K
        selected=np.where(a>0)[0]; i,j=selected[:2]
        assert np.isclose(np.log(a[i]/a[j]),np.log(n[i]/n[j])+.5*np.log(max(z[i],FLOOR)/max(z[j],FLOOR)))
    B=rng.integers(0,N)
    ids=set(range(int(B)))
    a=expected[0]; sel=set(np.where(a>0)[0]); b=len(ids&sel)
    assert max(0,K-(N-B))<=b<=min(K,B)
    if 0<B<N:
        A_B=b/B
        R_H=len((set(range(N))-ids)-sel)/(N-B)
        assert np.isclose(R_H,(N-B-K+B*A_B)/(N-B))
    W=sum(a[list(ids)])
    if 0<W<1-1e-12:
        d=rng.normal(size=(N,12))
        dB=(a[list(ids)]@d[list(ids)])/W
        honest=list(set(range(N))-ids); dH=(a[honest]@d[honest])/(1-W)
        assert np.linalg.norm(a@d-dH)<=W*(np.linalg.norm(dB)+np.linalg.norm(dH))+1e-10
        S_B=sum(a[i]*np.linalg.norm(d[i]) for i in ids)
        S_H=sum(a[i]*np.linalg.norm(d[i]) for i in honest)
        assert np.linalg.norm(a@d-dH)<=S_B+W/(1-W)*S_H+1e-10
    C=8; p=rng.dirichlet(np.ones(C)); eta=rng.uniform(0,(C-1)/C)
    pp=(1-C*eta/(C-1))*p+C*eta/(C-1)*np.ones(C)/C
    assert -sum(pp*np.log(pp))>=-sum(p*np.log(p))-1e-12
print('PASS: 1000 synthetic cases, both matched code implementations, weight/selection/odds, budget, admission/rejection identity, entropy and both perturbation bounds.')

for n in range(2,31):
    for b_total in range(1,n):
        for k in range(1,n+1):
            for b in range(max(0,k-(n-b_total)),min(k,b_total)+1):
                assert np.isclose((n-b_total-k+b)/(n-b_total),(n-b_total-k+b_total*(b/b_total))/(n-b_total))
print('PASS: exhaustive count identity for feasible N=2..30, B, K, b.')
