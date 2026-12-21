# QCS-FL: PRE-SPECIFIED LARGEST-SILO STRESS COMPARISON (single Google Colab cell)
# Paste this entire file into ONE new GPU Colab cell. Do not upload the file.
# Frozen QCS-FL, matched adapted FLTrust and utility-only Top-K; no retuning.
# BloodMNIST: 6 fresh independent partition/initialization seeds (20--25).
# 80% symmetric noise in the largest client by pre-corruption training sample count.
# 18 full runs. 3 short smoke checks use the monitor set, not official test scores.
# Primary: paired test accuracy; both comparisons reported regardless of direction.
# Secondary: macro-F1, balanced accuracy, worst class recall, corrupted magnitude
# share, clean rejection and elapsed runtime. Results do not establish noninferiority.
# Run every planned seed. Never stop, tune or choose conditions using test results.
# This is a severe high-quantity stress scenario, not evidence of universal superiority.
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
OUT = Path('/content/drive/MyDrive/QCS_FL_LARGEST_SILO_20261220')
OUT.mkdir(parents=True, exist_ok=True)
DATA = '/content/medmnist_data'
METHODS = ('qcs_fl', 'fltrust_adapted', 'validation_topk')
SEEDS = (20, 21, 22, 23, 24, 25)
ETA = 0.8
EXPECTED = len(METHODS) * len(SEEDS)
N, K, ROOT_N, ROUNDS, EPOCHS, BATCH = 5, 4, 500, 20, 3, 32
RHO = 5e-4  # inherited from prior QCS v9 runner, fixed before new runs
EPS, FLOOR = 1e-12, 1e-8
CONFIG = {'dataset':'bloodmnist','seeds':list(SEEDS),'rounds':ROUNDS,'local_epochs':EPOCHS,
          'clients':N,'topk':K,'alpha':1.0,'score_root_n':ROOT_N,'batch_size':BATCH,
          'label_smoothing':0.1,'lr':0.0005,'min_lr':0.000001,'weight_decay':0.0001,
          'zeno_rho_delta':RHO,'methods':list(METHODS),'corrupted_client_rule':'largest by pre-corruption sample count; ties lowest index',
          'noise':[ETA],'test_once':'best checkpoint','protocol':'largest_silo_20261220_v1',
          'analysis':'paired accuracy means, exact one-sided sign tests Holm corrected across 2 comparisons, secondary descriptive metrics; no noninferiority claim',
          'torch':torch.__version__,'medmnist':medmnist.__version__}
# Guard against accidental pooling of runs from changed settings.
if (OUT/'config.json').exists() and json.loads((OUT/'config.json').read_text()) != CONFIG:
    raise RuntimeError('Existing output configuration differs. Do not mix experiments.')
(OUT/'config.json').write_text(json.dumps(CONFIG,indent=2))
print('GPU:',torch.cuda.get_device_name(0),'| output:',OUT,flush=True)
# Preserve current experiment cell if IPython supplies it.
try:
    cell_source = get_ipython().history_manager.input_hist_raw[-1]
    if 'QCS-FL: PRE-SPECIFIED LARGEST-SILO' in cell_source:
        (OUT/'experiment_cell.py').write_text(cell_source)
except Exception:
    pass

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
        "balanced_acc": float(recall[valid].mean()) if bool(valid.any()) else 0.0,
        "worst_class_recall": float(recall[valid].min()) if bool(valid.any()) else 0.0,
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
    bad=int(np.argmax(sizes)) if eta>0 else -1  # ties use lowest index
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
    tm=evaluate_full(model,monitor_loader if smoke else test_loader,criterion,DEVICE,classes)
    rdf=pd.DataFrame(rows); cdf=pd.DataFrame(client_rows)
    rdf.to_csv(folder/'rounds.csv',index=False); cdf.to_csv(folder/'clients.csv',index=False)
    def mean_or_none(field):
        x=rdf[field].mean(); return float(x) if pd.notna(x) else None
    summary={'method':method,'dataset':'bloodmnist','seed':seed,'noise':eta,'smoke':smoke,
             'partition_hash':shared_hash,'corrupted_client':bad,'actual_flip_rate':len(flipped)/sizes[bad] if bad>=0 else 0.,
             'best_round':best_round,'monitor_accuracy':best_acc,'test_accuracy':tm['acc'],
             'test_macro_f1':tm['macro_f1'],'test_balanced_accuracy':tm['balanced_acc'],
             'test_worst_class_recall':tm['worst_class_recall'],'partition_rule':'largest',
             'evaluation_split':'monitor' if smoke else 'official_test','clean_rejection':mean_or_none('clean_rejection'),
             'corrupt_admission':mean_or_none('corrupt_admission'),'corrupt_mix_weight':mean_or_none('corrupt_mix_weight'),
             'corrupt_norm_share':mean_or_none('corrupt_norm_share'),'corrupt_sample_share':mean_or_none('base_corrupt_sample_share'),
             'total_seconds':time.perf_counter()-start,'rounds':total_rounds}
    if smoke:
        for key in list(summary):
            if key.startswith("test_"):
                summary["smoke_monitor_" + key[5:]] = summary.pop(key)
    atomic_json(folder/'summary.json',summary)
    del model, ds, best_state
    torch.cuda.empty_cache()
    print('COMPLETED:',summary,flush=True)


def sign_p(wins, losses):
    # One-sided exact sign test, conditional on non-ties (seed-wise win probability).
    n = wins + losses
    return sum(math.comb(n,k) for k in range(wins,n+1)) / 2**n if n else 1.0


def holm_adjust(pvalues):
    order = sorted(range(len(pvalues)),key=lambda j:pvalues[j])
    out = [0.0]*len(pvalues); running=0.0
    for rank,j in enumerate(order):
        running=max(running,(len(pvalues)-rank)*pvalues[j])
        out[j]=min(1.0,running)
    return out


def comparative_analysis(df):
    # Formal comparison is calculated only once all 18 planned runs exist.
    # Do not change the planned sample count or stop early for favorable results.
    cols=['test_accuracy','test_macro_f1','test_balanced_accuracy','test_worst_class_recall',
          'corrupt_norm_share','clean_rejection','total_seconds']
    assert len(df)==EXPECTED and set(df.seed)==set(SEEDS)
    assert not df.duplicated(['seed','method']).any()
    assert df.groupby('seed').method.nunique().eq(len(METHODS)).all()
    assert set(df.method)==set(METHODS) and df.noise.eq(ETA).all()
    assert df.groupby('seed').partition_hash.nunique().eq(1).all()
    assert df.evaluation_split.eq('official_test').all()
    df.groupby('method')[cols].agg(['mean','std','count']).to_csv(OUT/'summary.csv')
    q=df[df.method=='qcs_fl'].set_index('seed').sort_index()
    paired=[]; comparisons=[]
    for b_name in METHODS[1:]:
        b=df[df.method==b_name].set_index('seed').sort_index()
        assert q.index.equals(b.index)
        a=100*(q.test_accuracy-b.test_accuracy)
        f=100*(q.test_macro_f1-b.test_macro_f1)
        ba=100*(q.test_balanced_accuracy-b.test_balanced_accuracy)
        worst=100*(q.test_worst_class_recall-b.test_worst_class_recall)
        m=100*(q.corrupt_norm_share-b.corrupt_norm_share)
        ts=q.total_seconds-b.total_seconds
        for seed in q.index:
            paired.append({'seed':int(seed),'baseline':b_name,'accuracy_diff_pp':a.loc[seed],
                           'macro_f1_diff_pp':f.loc[seed],'balanced_accuracy_diff_pp':ba.loc[seed],
                           'worst_class_recall_diff_pp':worst.loc[seed],
                           'corrupt_magnitude_share_diff_pp':m.loc[seed],'runtime_diff_s':ts.loc[seed],
                           'joint_accuracy_and_suppression_win':int(a.loc[seed]>0 and m.loc[seed]<0)})
        wins=int((a>0).sum()); losses=int((a<0).sum()); ties=int((a==0).sum())
        # Report a descriptive two-sided 95% paired t interval for the mean.
        # With only 6 pairs this interval is assumption-dependent, not a power guarantee.
        from scipy.stats import t as student_t
        h=float(student_t.ppf(.975,len(a)-1)*a.std(ddof=1)/math.sqrt(len(a)))
        comparisons.append({'baseline':b_name,'pairs':len(a),'mean_accuracy_diff_pp':a.mean(),
                            'accuracy_ci95_low_pp':a.mean()-h,'accuracy_ci95_high_pp':a.mean()+h,
                            'accuracy_wins':wins,'accuracy_losses':losses,'accuracy_ties':ties,
                            'one_sided_sign_p':sign_p(wins,losses),
                            'mean_macro_f1_diff_pp':f.mean(),'mean_balanced_accuracy_diff_pp':ba.mean(),
                            'mean_worst_class_recall_diff_pp':worst.mean(),
                            'mean_corrupt_magnitude_share_diff_pp':m.mean(),
                            'magnitude_share_reduction_percent':100*(1-q.corrupt_norm_share.mean()/b.corrupt_norm_share.mean()) if b.corrupt_norm_share.mean()>0 else np.nan,
                            'runtime_reduction_percent':100*(1-q.total_seconds.mean()/b.total_seconds.mean()),
                            'joint_wins':int(((a>0)&(m<0)).sum())})
    adj=holm_adjust([x['one_sided_sign_p'] for x in comparisons])
    for c,p in zip(comparisons,adj):
        c['holm_adjusted_one_sided_sign_p']=p
        c['positive_mean_and_sign_test_support']=(c['mean_accuracy_diff_pp']>0 and p<=.05)
    pair_df=pd.DataFrame(paired); comparison_df=pd.DataFrame(comparisons)
    pair_df.to_csv(OUT/'paired_differences.csv',index=False)
    comparison_df.to_csv(OUT/'comparison.csv',index=False)
    print('FINAL DESCRIPTIVE AND PAIRED COMPARISON (all planned runs):')
    print(comparison_df.to_string(index=False))
    success=bool(comparison_df.positive_mean_and_sign_test_support.all())
    print('Pre-specified accuracy-direction criterion met against BOTH baselines:',success)
    print('Even if met, this is evidence about seed-wise accuracy in this one controlled stress setting, not universal superiority.')
    print('If not met, do not claim superiority or noninferiority; retain and report all comparisons.')


def consolidate():
    data=[json.loads(p.read_text()) for p in (OUT/'full').glob('*/*/*/summary.json')]
    if not data: return
    df=pd.DataFrame(data).sort_values(['noise','seed','method'])
    assert len(df)<=EXPECTED and not df.duplicated(['seed','method']).any()
    assert set(df.seed).issubset(SEEDS) and set(df.method).issubset(METHODS)
    assert df.noise.eq(ETA).all() and not df.smoke.any()
    for seed,grp in df.groupby('seed'):
        assert grp.partition_hash.nunique()==1,(seed,'unmatched partition')
    df.to_csv(OUT/'all_runs.csv',index=False)
    if len(df)==EXPECTED:
        comparative_analysis(df)
    else:
        print(f'PROGRESS: {len(df)}/{EXPECTED} full runs; complete all planned pairs before analysis.',flush=True)
        remaining=(EXPECTED-len(df))*float(df.total_seconds.mean())/3600
        print(f'Approximate remaining GPU time: {remaining:.1f} hours',flush=True)
    import zipfile
    zpath=OUT/'QCS_FL_Largest_Silo_Results.zip'
    with zipfile.ZipFile(str(zpath)+'.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for f in OUT.glob('*.csv'): z.write(f,f.name)
        z.write(OUT/'config.json','config.json')
        if (OUT/'experiment_cell.py').exists(): z.write(OUT/'experiment_cell.py','experiment_cell.py')
        for f in (OUT/'full').rglob('*'):
            if f.is_file() and f.suffix in ('.csv','.json'): z.write(f,str(f.relative_to(OUT)))
    os.replace(str(zpath)+'.tmp',zpath)


# 3 technical smoke checks, then all 18 pre-specified runs. Resume from Drive.
for method in METHODS:
    run_one(method,0,ETA,smoke=True)
for seed in SEEDS:
    for method in METHODS:
        run_one(method,seed,ETA)
        consolidate()
print('DONE. Results archive ready: QCS_FL_Largest_Silo_Results.zip.',flush=True)
files.download(str(OUT/'QCS_FL_Largest_Silo_Results.zip'))