"""Fine-tune the Moondream vision encoder for burn degree with early stopping.

Outer 5-fold test sets are only scored once, after training. Early stopping, LR
decay and the choice between configs use the inner validation split only.

  python scripts/finetune.py .           full run
  python scripts/finetune.py . --smoke   one fold, two epochs
"""
import argparse, copy, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from splits import loose_groups

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
ROOT = Path(args.root)
OUT = ROOT / "results"
SIZE, BATCH = 378, 32
MAX_EPOCHS = 2 if args.smoke else 40
PATIENCE, MIN_DELTA = 6, 0.005
CONFIGS = {"head_only": 0, "top4_blocks": 4}
HEAD_LR, ENC_LR = 1e-3, 1e-5


def load_vision():
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        "vikhyatk/moondream2", revision="2025-06-21", trust_remote_code=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}).model
    encoder = sys.modules[type(model).__module__].vision_encoder
    vision, cfg = model.vision.float(), model.config.vision
    del model
    torch.cuda.empty_cache()
    return vision, cfg, encoder


class Net(nn.Module):
    def __init__(self, vision, cfg, encoder, n_blocks):
        super().__init__()
        self.vision, self.cfg, self.encoder = vision, cfg, encoder
        self.head = nn.Sequential(nn.LayerNorm(cfg.enc_dim), nn.Dropout(0.3), nn.Linear(cfg.enc_dim, 3))
        vision.requires_grad_(False)
        if n_blocks:
            vision.blocks[-n_blocks:].requires_grad_(True)
            vision.post_ln.requires_grad_(True)

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = self.encoder(x, self.vision, self.cfg).mean(1)
        return self.head(f.float())


def augment(x):
    """Geometry and mild brightness only: hue carries the depth signal, so it stays."""
    b = x.shape[0]
    r = lambda lo, hi: torch.empty(b, device=x.device).uniform_(lo, hi)
    ang, s = r(-15, 15).deg2rad(), r(0.85, 1.15)
    flip = torch.where(torch.rand(b, device=x.device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1] = ang.cos() * s * flip, -ang.sin() * s
    theta[:, 1, 0], theta[:, 1, 1] = ang.sin() * s * flip, ang.cos() * s
    theta[:, 0, 2], theta[:, 1, 2] = r(-0.08, 0.08), r(-0.08, 0.08)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                      padding_mode="reflection", align_corners=False)
    return (x * r(0.9, 1.1)[:, None, None, None]).clamp(-1, 1)


def as_input(imgs, idx):
    return imgs[idx].float().div_(127.5).sub_(1)


@torch.no_grad()
def predict(net, imgs, idx):
    net.eval()
    out = [net(as_input(imgs, idx[i:i + 64])) for i in range(0, len(idx), 64)]
    return torch.cat(out)


def train_run(net, imgs, y, tr, va, n_blocks, tag, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr].cpu().numpy(), minlength=3)), dtype=torch.float32, device="cuda")
    groups = [{"params": net.head.parameters(), "lr": HEAD_LR}]
    if n_blocks:
        groups.append({"params": [p for p in net.vision.parameters() if p.requires_grad], "lr": ENC_LR})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2, threshold=MIN_DELTA, threshold_mode="abs")
    trainable = {k: v for k, v in net.named_parameters() if v.requires_grad}
    best, best_loss, best_epoch, wait, history = None, float("inf"), 0, 0, []
    probe = rng.choice(tr, min(len(va), len(tr)), replace=False)
    t_idx = torch.as_tensor(tr, device="cuda")
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        perm = t_idx[torch.randperm(len(t_idx), device="cuda")]
        for i in range(0, len(perm) - 1, BATCH):
            b = perm[i:i + BATCH]
            loss = F.cross_entropy(net(augment(as_input(imgs, b))), y[b], weight=w, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.values(), 1.0)
            opt.step()
        v_idx, p_idx = torch.as_tensor(va, device="cuda"), torch.as_tensor(probe, device="cuda")
        v_logits, p_logits = predict(net, imgs, v_idx), predict(net, imgs, p_idx)
        v_loss = F.cross_entropy(v_logits, y[v_idx], weight=w).item()
        p_loss = F.cross_entropy(p_logits, y[p_idx], weight=w).item()
        v_bal = balanced_accuracy_score(y[v_idx].cpu(), v_logits.argmax(1).cpu())
        sched.step(v_loss)
        history.append(dict(tag=tag, epoch=epoch, train_loss=p_loss, val_loss=v_loss, val_bal=v_bal, lr=opt.param_groups[0]["lr"]))
        print(f"{tag} ep{epoch:02d} train {p_loss:.3f} val {v_loss:.3f} val_bal {v_bal:.3f} lr {opt.param_groups[0]['lr']:.1e}", flush=True)
        if v_loss < best_loss - MIN_DELTA:
            best_loss, best_epoch, wait = v_loss, epoch, 0
            best = {k: v.detach().clone() for k, v in trainable.items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"{tag} early stop at ep{epoch}, best ep{best_epoch}", flush=True)
                break
    for k, v in trainable.items():
        v.data.copy_(best[k])
    return dict(best_epoch=best_epoch, stopped_epoch=history[-1]["epoch"], best_val_loss=best_loss,
                val_bal=history[best_epoch - 1]["val_bal"], train_loss_at_best=history[best_epoch - 1]["train_loss"]), history


def split_inner(y, g, tr, seed):
    a, b = next(StratifiedGroupKFold(6, shuffle=True, random_state=seed).split(tr, y[tr], g[tr]))
    return tr[a], tr[b]


def scores(t, p):
    return dict(balanced_accuracy=float(balanced_accuracy_score(t, p)), accuracy=float((t == p).mean()),
                kappa_quadratic=float(cohen_kappa_score(t, p, weights="quadratic")))


ev = pd.read_csv(ROOT / "data" / "eval_set.csv")
g_all = loose_groups(ev.path)
mask = (ev.degree > 0).to_numpy()
sub = ev[mask].reset_index(drop=True)
y_np, g = sub.degree.to_numpy() - 1, g_all[mask]
imgs = torch.stack([torch.from_numpy(np.array(Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))).permute(2, 0, 1)
                    for p in tqdm(sub.path, desc="load")]).cuda()
y = torch.as_tensor(y_np, device="cuda")
X_frozen = np.load(OUT / "features_moondream.npy")[mask]
vision, cfg, encoder = load_vision()
pristine = copy.deepcopy(vision.state_dict())

folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X_frozen, y_np, g))[:1 if args.smoke else 5]
pred = {k: np.zeros(len(y_np), int) - 1 for k in CONFIGS}
pred["frozen_logreg"] = np.zeros(len(y_np), int) - 1
runs, history = [], []
start = time.time()
for f, (tr, te) in enumerate(folds):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
    pred["frozen_logreg"][te] = clf.fit(X_frozen[tr], y_np[tr]).predict(X_frozen[te])
    t_in, v_in = split_inner(y_np, g, tr, f)
    assert not set(g[t_in]) & set(g[v_in]) and not set(g[tr]) & set(g[te])
    for name, k in CONFIGS.items():
        vision.load_state_dict(pristine)
        net = Net(vision, cfg, encoder, k).cuda()
        info, h = train_run(net, imgs, y, t_in, v_in, k, f"{name}/f{f}", f)
        pred[name][te] = predict(net, imgs, torch.as_tensor(te, device="cuda")).argmax(1).cpu().numpy()
        info.update(config=name, fold=f, test=scores(y_np[te], pred[name][te]))
        runs.append(info)
        history += h
        print(json.dumps(info), flush=True)
        del net

done = pred["frozen_logreg"] >= 0
res = {"minutes": round((time.time() - start) / 60, 1), "n": int(done.sum()), "per_run": runs}
for name, p in pred.items():
    t, q = y_np[done], p[done]
    c = confusion_matrix(t, q, labels=[0, 1, 2])
    res[name] = dict(scores(t, q), recall_per_class=(np.diag(c) / c.sum(1)).round(3).tolist(), confusion=c.tolist())
    if name in CONFIGS:
        rs = [r for r in runs if r["config"] == name]
        res[name].update(mean_val_loss=float(np.mean([r["best_val_loss"] for r in rs])),
                         fold_balanced=[round(r["test"]["balanced_accuracy"], 3) for r in rs],
                         best_epochs=[r["best_epoch"] for r in rs], stopped_epochs=[r["stopped_epoch"] for r in rs])
rng = np.random.default_rng(0)
a, b = pred["top4_blocks"][done], pred["frozen_logreg"][done]
t = y_np[done]
diff = []
for _ in range(2000):
    i = rng.integers(0, len(t), len(t))
    diff.append(balanced_accuracy_score(t[i], a[i]) - balanced_accuracy_score(t[i], b[i]))
res["top4_minus_frozen_ci95"] = np.percentile(diff, [2.5, 97.5]).round(3).tolist()
res["chosen_by_val_loss"] = min(CONFIGS, key=lambda k: res[k]["mean_val_loss"])
suffix = "_smoke" if args.smoke else ""
pd.DataFrame(history).to_csv(OUT / f"finetune_history{suffix}.csv", index=False)
(OUT / f"finetune_metrics{suffix}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "per_run"}, indent=1))

if not args.smoke:
    # final model for later use: its quality is the cross-validated estimate above, not a new test
    name = res["chosen_by_val_loss"]
    idx = np.arange(len(y_np))
    t_in, v_in = split_inner(y_np, g, idx, 99)
    vision.load_state_dict(pristine)
    net = Net(vision, cfg, encoder, CONFIGS[name]).cuda()
    info, _ = train_run(net, imgs, y, t_in, v_in, CONFIGS[name], f"final/{name}", 99)
    (ROOT / "models").mkdir(exist_ok=True)
    keep = {k: v.cpu() for k, v in net.state_dict().items() if k.startswith("head") or dict(net.named_parameters()).get(k, torch.empty(0)).requires_grad}
    torch.save({"state": keep, "config": name, "revision": "2025-06-21", "classes": [1, 2, 3], "info": info}, ROOT / "models" / "burn_degree.pt")
    print("saved", name, info)
