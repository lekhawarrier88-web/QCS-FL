# QCS-FL — FINAL MATCHED COMPARISON (one Colab cell; no notebook/file upload)
# Paste the entire file in a GPU Colab cell, then Run. Finished runs persist on Drive.
# Frozen study: BloodMNIST, five fresh paired seeds, 80% noise in one of five silos,
# six methods. Clean control: FedAvg and QCS-FL only. 40 full runs total.
# Separate from original study; equal labeled scoring/root set (500) and monitor split.
# Smoke runs are technical checks only, excluded from the publication outputs.
# Zeno and FLTrust are explicitly multi-local-step AdamW adaptations, not exact
# replications of their original gradient-based protocols. No test-based tuning.
import os, sys, subprocess, json, math, random, time, copy, hashlib, shutil
from pathlib import Path
subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'medmnist==3.0.2'], check=True)
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import medmnist
from medmnist import INFO
from google.colab import drive, files
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
if not torch.cuda.is_available():
    raise RuntimeError('Select GPU: Runtime > Change runtime type > T4 GPU, then rerun.')
DEVICE = torch.device('cuda')
DATASET_PRESETS = {'bloodmnist': {}}
OUT = Path('/content/drive/MyDrive/QCS_FL_FINAL_MATCHED_20261218')
OUT.mkdir(parents=True, exist_ok=True)
DATA = '/content/medmnist_data'
METHODS = ('fedavg', 'qcs_fl', 'validation_topk', 'zeno_adapted', 'fltrust_adapted', 'fedavg_ft')
SEEDS = (15, 16, 17, 18, 19)
N, K, ROOT_N, ROUNDS, EPOCHS, BATCH = 5, 4, 500, 20, 3, 32
RHO = 5e-4  # inherited from prior QCS v9 runner, fixed before new runs
EPS, FLOOR = 1e-12, 1e-8
CONFIG = {'dataset':'bloodmnist','seeds':list(SEEDS),'rounds':ROUNDS,'local_epochs':EPOCHS,
          'clients':N,'topk':K,'alpha':1.0,'score_root_n':ROOT_N,'batch_size':BATCH,
          'label_smoothing':0.1,'lr':0.0005,'min_lr':0.000001,'weight_decay':0.0001,
          'zeno_rho_delta':RHO,'methods':list(METHODS),'clean_methods':['fedavg','qcs_fl'],
          'noise':[0.8,0.0],'test_once':'best checkpoint','protocol':'matched_server_20261218_v1',
          'torch':torch.__version__,'medmnist':medmnist.__version__}
# Guard against accidental pooling of runs from changed settings.
if (OUT/'config.json').exists() and json.loads((OUT/'config.json').read_text()) != CONFIG:
    raise RuntimeError('Existing output configuration differs. Do not mix experiments.')
(OUT/'config.json').write_text(json.dumps(CONFIG,indent=2))
print('GPU:',torch.cuda.get_device_name(0),'| output:',OUT,flush=True)

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Timer:
    """Wall-clock timer that synchronizes CUDA so GPU work is counted."""

    def __init__(self, device):
        self.cuda = device.type == "cuda"

    def now(self):
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()


# ---------------------------------------------------------------------
# Model: ResNet18 with GroupNorm (CIFAR-style stem for 32x32 inputs)
# ---------------------------------------------------------------------

def gn(channels: int) -> nn.GroupNorm:
    groups = max(1, channels // 16)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class BasicBlockGN(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.gn1 = gn(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.gn2 = gn(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False), gn(planes))

    def forward(self, x):
        out = F.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18GN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False)
        self.gn1 = gn(64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, blocks, stride):
        layers = []
        for s in [stride] + [1] * (blocks - 1):
            layers.append(BasicBlockGN(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.gn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))


def build_model(in_channels, num_classes, device):
    return ResNet18GN(in_channels, num_classes).to(device)


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------

class TensorDatasetWithTransform(Dataset):
    def __init__(self, x, y, transform=None):
        self.x = x.float()
        self.y = y.long().view(-1)
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.x[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.y[idx]


def pad_to_32(x):
    if tuple(x.shape[-2:]) == (28, 28):
        return F.pad(x, (2, 2, 2, 2))
    return x


def medmnist_to_tensor(ds):
    x = torch.tensor(ds.imgs)
    y = torch.tensor(ds.labels).view(-1)
    if x.ndim == 3:
        x = x.unsqueeze(-1)
    x = x.permute(0, 3, 1, 2).float().div(255.0)
    return pad_to_32(x), y


def load_dataset(name, data_root, max_train=0):
    """Official MedMNIST train/val/test splits (28x28, padded to 32x32)."""
    if medmnist is None:
        raise ImportError("Install MedMNIST first: pip install medmnist")
    if name not in DATASET_PRESETS:
        raise ValueError(f"Unsupported dataset: {name}")
    info = INFO[name] if name != "cifar10" else {"label": list(range(10))}
    DataClass = getattr(medmnist, info["python_class"]) if name != "cifar10" else None
    root = os.path.abspath(data_root)
    os.makedirs(root, exist_ok=True)
    if name == "cifar10":
        from torchvision.datasets import CIFAR10
        def tensors(ds):
            return torch.from_numpy(ds.data).permute(0,3,1,2).float()/255, torch.tensor(ds.targets)
        x,y = tensors(CIFAR10(root, train=True, download=True))
        rng = np.random.default_rng(2026)
        vi = np.concatenate([rng.choice(np.where(y.numpy()==c)[0],500,replace=False) for c in range(10)])
        ti = np.setdiff1d(np.arange(len(y)),vi)
        splits = {"train":(x[ti],y[ti]), "val":(x[vi],y[vi]), "test":tensors(CIFAR10(root,train=False,download=True))}
    else:
        splits = {s: medmnist_to_tensor(DataClass(split=s, root=root, download=True)) for s in ["train", "val", "test"]}
    x_train, y_train = splits["train"]
    if max_train and max_train < len(y_train):  # smoke tests only
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(y_train), generator=g)[:max_train]
        x_train, y_train = x_train[idx], y_train[idx]
    mean = x_train.mean(dim=(0, 2, 3), keepdim=True)  # train statistics only
    std = x_train.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    norm = lambda t: (t - mean) / std

    aug = None
    if transforms is not None:
        if name == "cifar10":
            aug = transforms.Compose([transforms.RandomCrop(32,padding=4), transforms.RandomHorizontalFlip()])
        elif name == "pathmnist":
            aug = transforms.Compose([transforms.RandomHorizontalFlip(),
                                      transforms.RandomVerticalFlip(),
                                      transforms.RandomRotation(10)])
        elif name == "bloodmnist":
            aug = transforms.Compose([transforms.RandomHorizontalFlip(),
                                      transforms.RandomVerticalFlip(),
                                      transforms.RandomRotation(15)])
        else:
            aug = transforms.Compose([transforms.RandomRotation(10)])

    xt = norm(x_train)  # one normalized copy shared by both training views
    train_ds = TensorDatasetWithTransform(xt, y_train, aug)
    train_eval_ds = TensorDatasetWithTransform(xt, y_train, None)
    val_ds = TensorDatasetWithTransform(norm(splits["val"][0]), splits["val"][1], None)
    test_ds = TensorDatasetWithTransform(norm(splits["test"][0]), splits["test"][1], None)
    return train_ds, train_eval_ds, val_ds, test_ds, x_train.shape[1], len(info["label"])


def dirichlet_partition(targets, n_clients, beta, min_size=10, seed=0):
    """Label-skew Dirichlet partition with a soft cap of N/n_clients per client."""
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    num_classes = int(targets.max()) + 1
    for _ in range(10000):
        idx_batch = [[] for _ in range(n_clients)]
        for c in range(num_classes):
            idx_c = np.where(targets == c)[0]
            rng.shuffle(idx_c)
            p = rng.dirichlet(np.repeat(beta, n_clients))
            mask = np.array([len(b) < len(targets) / n_clients for b in idx_batch], dtype=float)
            p = p * mask
            p = np.ones(n_clients) / n_clients if p.sum() <= 0 else p / p.sum()
            cuts = (np.cumsum(p)[:-1] * len(idx_c)).astype(int)
            for j, part in enumerate(np.split(idx_c, cuts)):
                idx_batch[j].extend(part.tolist())
        if min(len(b) for b in idx_batch) >= min_size:
            for b in idx_batch:
                rng.shuffle(b)
            return {j: np.asarray(idx_batch[j], dtype=np.int64) for j in range(n_clients)}
    raise RuntimeError("Could not build a Dirichlet partition with min_size.")


@torch.no_grad()
def evaluate_full(model, loader, loss_fn, device, num_classes):
    model.eval()
    loss_sum, total = 0.0, 0
    conf = torch.zeros(num_classes * num_classes, dtype=torch.long)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += loss_fn(logits, y).item() * y.size(0)
        total += y.size(0)
        pred = logits.argmax(1)
        conf += torch.bincount((y * num_classes + pred).cpu(),
                               minlength=num_classes * num_classes)
    conf = conf.view(num_classes, num_classes).float()
    tp = conf.diag()
    support = conf.sum(1)
    precision = tp / conf.sum(0).clamp_min(1.0)
    recall = tp / support.clamp_min(1.0)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    valid = support > 0
    return {
        "loss": loss_sum / max(1, total),
        "acc": float(tp.sum() / max(1.0, float(conf.sum()))),
        "macro_f1": float(f1[valid].mean()) if bool(valid.any()) else 0.0,
        "weighted_f1": float((f1 * support).sum() / support.sum().clamp_min(1.0)),
    }



def norm01(x):
    x = np.asarray(x, dtype=float)
    if np.allclose(x.max(), x.min()):
        return np.ones_like(x)
    return (x-x.min())/(x.max()-x.min()+EPS)


def qcs_weights(gains, losses, sizes, reliability):
    inv = 1/(np.asarray(losses)+EPS)
    utility = 0.70*norm01(gains)+0.30*inv/(inv.sum()+EPS)
    reliability = 0.8*reliability+0.2*utility
    qci = 0.625*norm01(utility)+0.375*norm01(reliability)
    s = np.maximum(norm01(qci), FLOOR)
    z = s/(s.max()+EPS)
    selected = np.argsort(z)[::-1][:K]
    w = np.zeros(N)
    w[selected] = sizes[selected]*np.maximum(z[selected],FLOOR)**0.5
    w /= w.sum()
    return w, reliability, utility, qci, z


def loader(dataset, indices=None, train=False, seed=0, batch=BATCH):
    ds = dataset if indices is None else Subset(dataset, np.asarray(indices,dtype=int).tolist())
    return DataLoader(ds,batch_size=batch,shuffle=train,num_workers=0,
                      generator=torch.Generator().manual_seed(int(seed)),pin_memory=True)


def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def delta(old, new):
    return {k:new[k]-old[k] for k in old}


def dot(a,b):
    return sum(float(torch.sum(a[k].float()*b[k].float())) for k in a)


def train(model, batches, criterion, lr, seed, epochs=1, steps=None):
    set_seed(seed)
    model.train()
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    n=0
    for _ in range(epochs if steps is None else math.ceil(steps/len(batches))):
        for x,y in batches:
            x,y=x.to(DEVICE, non_blocking=True),y.to(DEVICE, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            loss=criterion(model(x),y)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward(); optim.step(); n+=1
            if steps is not None and n>=steps: return n
    return n


def select_size(scores,sizes):
    selected = np.argsort(scores)[::-1][:K]
    w = np.zeros(N); w[selected] = sizes[selected]; w /= w.sum()
    return w


def atomic_json(p,obj):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(tmp,p)


def run_one(method, seed, eta, smoke=False):
    folder=OUT/('technical_smoke' if smoke else 'full')/f'noise_{int(100*eta):02d}'/f'seed_{seed:02d}'/method
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():
        print('SKIP',folder.relative_to(OUT),flush=True); return
    set_seed(seed)
    tr,_,val,test,ch,classes=load_dataset('bloodmnist',DATA,500 if smoke else 0)
    parts=dirichlet_partition(tr.y.numpy(),N,1.0,min_size=10,seed=seed)
    sizes=np.array([len(parts[i]) for i in range(N)],dtype=float)
    nrng=np.random.default_rng(10_000+seed)
    bad=int(nrng.choice(N,size=1,replace=False)[0]) if eta>0 else -1
    flipped=np.array([],dtype=int)
    if bad>=0:
        tr.y=tr.y.clone()
        idx=parts[bad]; flipped=idx[nrng.random(len(idx))<eta]
        tr.y[flipped]=(tr.y[flipped]+torch.as_tensor(nrng.integers(1,classes,size=len(flipped))))%classes
    srng=np.random.default_rng(20_000+seed)
    score_idx=srng.choice(len(val),ROOT_N,replace=False)
    monitor_idx=np.setdiff1d(np.arange(len(val)),score_idx)
    assert len(set(score_idx)&set(monitor_idx))==0
    assert sum(map(len,parts.values()))==len(tr) and len(set(np.concatenate(list(parts.values()))))==len(tr)
    partition={'parts':[parts[i].tolist() for i in range(N)],'sizes':sizes.astype(int).tolist(),
               'bad':bad,'flipped_indices':flipped.tolist(),'score_idx':score_idx.tolist(),
               'monitor_idx':monitor_idx.tolist()}
    shared_hash=hashlib.sha256(json.dumps(partition,sort_keys=True).encode()).hexdigest()
    atomic_json(folder/'partition.json',partition)
    score_loader=loader(val,score_idx,batch=128)
    monitor_loader=loader(val,monitor_idx,batch=128)
    test_loader=loader(test,batch=128)
    criterion=nn.CrossEntropyLoss(label_smoothing=0.1)
    set_seed(seed)
    model=build_model(ch,classes,DEVICE)
    reliability=np.full(N,0.5); total_rounds=2 if smoke else ROUNDS
    local_epochs=1 if smoke else EPOCHS
    rows=[]; client_rows=[]; best_acc=-1.; best_state=None; best_round=0; best_metrics=None
    start=time.perf_counter()
    for r in range(1,total_rounds+1):
        torch.cuda.synchronize(); t0=time.perf_counter()
        lr=1e-6+0.5*(5e-4-1e-6)*(1+math.cos(math.pi*(r-1)/max(1,total_rounds-1)))
        old=cpu_state(model); ds=[]; steps=[]; cand_acc=[]; cand_loss=[]
        base=None
        if method in ('qcs_fl','validation_topk','zeno_adapted'):
            base=evaluate_full(model,score_loader,criterion,DEVICE,classes)
        for i in range(N):
            model.load_state_dict(old)
            paired_seed=100_000*seed+100*r+i
            batches=loader(tr,parts[i],train=True,seed=paired_seed)
            steps.append(train(model,batches,criterion,lr,paired_seed,epochs=local_epochs))
            ds.append(delta(old,cpu_state(model)))
            if base is not None:
                cm=evaluate_full(model,score_loader,criterion,DEVICE,classes)
                cand_acc.append(cm['acc']); cand_loss.append(cm['loss'])
        torch.cuda.synchronize(); t_local=time.perf_counter()-t0
        norms=np.sqrt(np.maximum([dot(d,d) for d in ds],0))
        utility=np.full(N,np.nan); qci=np.full(N,np.nan); score=np.full(N,np.nan)
        coeff=np.zeros(N)
        if method=='qcs_fl':
            coeff,reliability,utility,qci,score=qcs_weights(np.asarray(cand_acc)-base['acc'],cand_loss,sizes,reliability)
            mix=coeff.copy()
        elif method=='validation_topk':
            # Accuracy/loss utility identical to QCS-FL. Remove temporal reliability and quality weighting.
            inv=1/(np.asarray(cand_loss)+EPS)
            utility=0.70*norm01(np.asarray(cand_acc)-base['acc'])+0.30*inv/(inv.sum()+EPS)
            score=utility.copy(); coeff=select_size(score,sizes); mix=coeff.copy()
        elif method=='zeno_adapted':
            # Zeno loss-decrease criterion applied to model deltas, rho in delta-space.
            # Equal average of top K (source Zeno), not QCS-FL sample-size weighting.
            score=base['loss']-np.asarray(cand_loss)-RHO*norms**2
            coeff[np.argsort(score)[::-1][:K]]=1./K; mix=coeff.copy()
        elif method=='fltrust_adapted':
            model.load_state_dict(old)
            root_seed=100_000*seed+100*r+50
            root=loader(val,score_idx,train=True,seed=root_seed)
            train(model,root,criterion,lr,root_seed,steps=max(1,int(round(np.mean(steps)))))
            d0=delta(old,cpu_state(model)); n0=math.sqrt(max(0,dot(d0,d0)))
            trust=np.array([max(0.,dot(d,d0)/(ni*n0)) if ni>EPS and n0>EPS else 0. for d,ni in zip(ds,norms)])
            score=trust.copy()
            mix=trust/trust.sum() if trust.sum()>EPS else np.zeros(N)
            coeff=np.divide(mix*n0,norms,out=np.zeros(N),where=norms>EPS)
            # All-zero trust => no update, not silent FedAvg fallback.
        else:
            coeff=sizes/sizes.sum(); mix=coeff.copy()
        assert np.isfinite(coeff).all() and (coeff>=0).all()
        assert np.isclose(mix.sum(),1.) or (method=='fltrust_adapted' and np.isclose(mix.sum(),0.))
        if method in ('qcs_fl','validation_topk','zeno_adapted'):
            assert int(np.count_nonzero(mix))==K
        model.load_state_dict({k:old[k]+sum(float(w)*d[k] for w,d in zip(coeff,ds)) for k in old})
        if method=='fedavg_ft':
            root_seed=100_000*seed+100*r+50
            train(model,loader(val,score_idx,train=True,seed=root_seed),criterion,lr,root_seed,epochs=1)
        # Only the disjoint monitor set may choose the checkpoint.
        mm=evaluate_full(model,monitor_loader,criterion,DEVICE,classes)
        if mm['acc']>best_acc+1e-4:
            best_acc=mm['acc']; best_round=r; best_state=cpu_state(model); best_metrics=mm.copy()
        influence=coeff*norms; influence=influence/influence.sum() if influence.sum()>EPS else np.zeros(N)
        admitted=mix>0
        # mix is nominal convex weighting; FLTrust coeff includes additional norm scaling.
        # influence is normalized magnitude share of client terms before any server fine-tuning,
        # not causal influence on test accuracy or a signed-vector attribution.
        clean=np.arange(N)!=bad
        torch.cuda.synchronize(); elapsed=time.perf_counter()-t0
        rows.append({'round':r,'monitor_acc':mm['acc'],'monitor_macro_f1':mm['macro_f1'],
                     'clean_rejection':float((~admitted[clean]).mean()),
                     'corrupt_admission':int(admitted[bad]) if bad>=0 else np.nan,
                     'corrupt_mix_weight':float(mix[bad]) if bad>=0 else np.nan,
                     'corrupt_norm_share':float(influence[bad]) if bad>=0 else np.nan,
                     'base_corrupt_sample_share':float(sizes[bad]/sizes.sum()) if bad>=0 else np.nan,
                     'candidate_stage_seconds':t_local,'round_seconds':elapsed})
        for i in range(N):
            client_rows.append({'round':r,'client':i,'size':int(sizes[i]),'corrupted':int(i==bad),
                               'admitted':int(admitted[i]),'mix_weight':mix[i],'delta_coefficient':coeff[i],
                               'delta_norm':norms[i],'norm_share':influence[i],'score':score[i],
                               'utility':utility[i],'qci':qci[i],
                               'candidate_acc':cand_acc[i] if cand_acc else np.nan,
                               'candidate_loss':cand_loss[i] if cand_loss else np.nan})
        print(f'{"SMOKE" if smoke else "FULL"} | {method} seed={seed} noise={eta:.1f} round={r}/{total_rounds} monitor={mm["acc"]:.4f} {elapsed:.1f}s',flush=True)
    assert best_state is not None
    model.load_state_dict(best_state)
    tm=evaluate_full(model,test_loader,criterion,DEVICE,classes)
    rdf=pd.DataFrame(rows); cdf=pd.DataFrame(client_rows)
    rdf.to_csv(folder/'rounds.csv',index=False); cdf.to_csv(folder/'clients.csv',index=False)
    def mean_or_none(field):
        x=rdf[field].mean(); return float(x) if pd.notna(x) else None
    summary={'method':method,'dataset':'bloodmnist','seed':seed,'noise':eta,'smoke':smoke,
             'partition_hash':shared_hash,'corrupted_client':bad,'actual_flip_rate':len(flipped)/sizes[bad] if bad>=0 else 0.,
             'best_round':best_round,'monitor_accuracy':best_acc,'test_accuracy':tm['acc'],
             'test_macro_f1':tm['macro_f1'],'clean_rejection':mean_or_none('clean_rejection'),
             'corrupt_admission':mean_or_none('corrupt_admission'),'corrupt_mix_weight':mean_or_none('corrupt_mix_weight'),
             'corrupt_norm_share':mean_or_none('corrupt_norm_share'),'corrupt_sample_share':mean_or_none('base_corrupt_sample_share'),
             'total_seconds':time.perf_counter()-start,'rounds':total_rounds}
    atomic_json(folder/'summary.json',summary)
    del model, ds, best_state
    torch.cuda.empty_cache()
    print('COMPLETED:',summary,flush=True)


def consolidate():
    data=[json.loads(p.read_text()) for p in (OUT/'full').glob('*/*/*/summary.json')]
    if not data:return
    df=pd.DataFrame(data).sort_values(['noise','seed','method'])
    for (eta,seed),grp in df.groupby(['noise','seed']):
        assert grp.partition_hash.nunique()==1, (eta,seed,'unmatched data')
    df.to_csv(OUT/'all_runs.csv',index=False)
    cols=['test_accuracy','test_macro_f1','clean_rejection','corrupt_admission','corrupt_mix_weight','corrupt_norm_share','total_seconds']
    df.groupby(['noise','method'])[cols].agg(['count','mean','std']).to_csv(OUT/'summary.csv')
    paired=[]
    for eta in sorted(df.noise.unique()):
        sub=df[df.noise==eta]
        q=sub[sub.method=='qcs_fl'].set_index('seed')
        for method in sorted(set(sub.method)-{'qcs_fl'}):
            b=sub[sub.method==method].set_index('seed'); ids=q.index.intersection(b.index)
            for s in ids:
                paired.append({'noise':eta,'baseline':method,'seed':s,'accuracy_diff_pp':100*(q.loc[s,'test_accuracy']-b.loc[s,'test_accuracy']),
                               'macro_f1_diff_pp':100*(q.loc[s,'test_macro_f1']-b.loc[s,'test_macro_f1'])})
    p=pd.DataFrame(paired)
    p.to_csv(OUT/'paired_differences.csv',index=False)
    if len(p):
        p.groupby(['noise','baseline'])[['accuracy_diff_pp','macro_f1_diff_pp']].agg(['count','mean','std','min','max']).to_csv(OUT/'paired_summary.csv')
    # Deliberately no confirmatory significance claim from five seed pairs. Report all seed differences.
    print(f'PROGRESS: {len(df)}/40 full runs complete',flush=True)
    remaining=(40-len(df))*float(df.total_seconds.mean())/3600
    print(f'Very rough remaining GPU time: {remaining:.1f} hours (method runtimes can differ)',flush=True)
    # Maintain a compact recoverable ZIP after every completed run (no smoke/model files).
    import zipfile
    zpath=OUT/'QCS_FL_Final_Matched_Results.zip'
    with zipfile.ZipFile(str(zpath)+'.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for f in OUT.glob('*.csv'): z.write(f,f.name)
        z.write(OUT/'config.json','config.json')
        for f in (OUT/'full').rglob('*'):
            if f.is_file() and f.suffix in ('.csv','.json'): z.write(f,str(f.relative_to(OUT)))
    os.replace(str(zpath)+'.tmp',zpath)

# One technical smoke pass, then the fixed full experiment. Re-executing resumes completed runs.
for m in METHODS:
    run_one(m,0,0.8,smoke=True)
for eta, methods in [(0.8,METHODS),(0.0,('fedavg','qcs_fl'))]:
    for seed in SEEDS:
        for m in methods:
            run_one(m,seed,eta)
            consolidate()
print('DONE. Results archive ready: QCS_FL_Final_Matched_Results.zip.',flush=True)
files.download(str(OUT/'QCS_FL_Final_Matched_Results.zip'))
