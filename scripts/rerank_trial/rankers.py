"""OOF pool A cho ba họ ranker mới, cùng feature và fold với mốc. py -3.14 rankers.py <xgb|cat|net> <fold,...>
Mỗi fold một tệp trong outputs/rerank_trial. Dừng sớm trên fold trong (f+1), như LightGBM của mốc."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs/ceiling/retrans"))
from common import *  # noqa: E402,F403

sys.stdout.reconfigure(encoding="utf-8")
RES = ROOT / "outputs/rerank_trial"


def fit_xgb(d, X, tr, va, seed):
    import xgboost as xgb
    n = lambda m: np.full(int(m.sum()) // POOL_K, POOL_K)  # noqa: E731
    a = xgb.QuantileDMatrix(X[tr], d.y[tr], group=n(tr), max_bin=128)
    b = xgb.QuantileDMatrix(X[va], d.y[va], group=n(va), ref=a, max_bin=128)
    p = dict(objective="rank:ndcg", eval_metric="ndcg@10", eta=0.05, max_depth=4, min_child_weight=5, subsample=0.8,
             colsample_bytree=0.5, reg_lambda=5.0, lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=20,
             tree_method="hist", max_bin=128, seed=seed, nthread=THREADS)
    m = xgb.train(p, a, 600, evals=[(b, "va")], early_stopping_rounds=50, verbose_eval=False)
    return lambda Z: m.predict(xgb.DMatrix(Z, nthread=THREADS), iteration_range=(0, m.best_iteration + 1)), m.best_iteration


def fit_cat(d, X, tr, va, seed):
    from catboost import CatBoost, Pool
    y = (d.y == 2).astype("float32")
    a, b = (Pool(X[m], y[m], group_id=d.g[m]) for m in (tr, va))
    m = CatBoost(dict(loss_function="QuerySoftMax", eval_metric="NDCG:top=10", iterations=600, learning_rate=0.06, depth=5,
                      l2_leaf_reg=10, border_count=64, random_seed=seed, thread_count=THREADS, od_type="Iter", od_wait=50,
                      metric_period=5, use_best_model=True, verbose=False, allow_writing_files=False))
    m.fit(a, eval_set=b)
    return m.predict, m.tree_count_


def fit_net(d, X, tr, va, seed):
    """Self-attention giữa các ứng viên của một claim (không mã hóa vị trí), loss softmax theo danh sách."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    miss = np.isnan(X).reshape(d.G, POOL_K, -1)
    keep = miss.any((0, 1))
    mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0)
    sd[~(sd > 0)] = 1
    Z = np.clip(np.nan_to_num((X - mu) / sd), -5, 5).reshape(d.G, POOL_K, -1)
    Z = torch.from_numpy(np.concatenate([Z, miss[:, :, keep]], 2).astype("float32")).cuda()
    Y = torch.from_numpy((d.y.reshape(d.G, POOL_K) == 2).astype("float32")).cuda()
    gt, gv = (np.unique(d.g[m]) for m in (tr, va))
    gt = gt[Y[gt].sum(1).cpu().numpy() > 0]

    class Net(nn.Module):
        def __init__(self, n, h=64):
            super().__init__()
            self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(n, h), nn.GELU())
            self.enc = nn.ModuleList(nn.TransformerEncoderLayer(h, 4, 128, 0.3, "gelu", batch_first=True, norm_first=True) for _ in range(2))
            self.out, self.skip = nn.Linear(h, 1), nn.Linear(n, 1)

        def forward(self, x):
            h = self.inp(x)
            for e in self.enc:
                h = e(h)
            return (self.out(h) + self.skip(x)).squeeze(-1)

    net = Net(Z.shape[2]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    rng, best, wait, disc = np.random.default_rng(seed), (-1, None, 0), 0, 1 / torch.log2(torch.arange(2, 12).float()).cuda()

    def score():
        net.eval()
        with torch.inference_mode():
            return torch.cat([net(Z[i:i + 64]).float() for i in range(0, d.G, 64)])

    for ep in range(60):
        net.train()
        p = rng.permutation(gt)
        for i in range(0, len(p), 32):
            b = p[i:i + 32]
            loss = -((Y[b] / Y[b].sum(1, keepdim=True)) * net(Z[b]).log_softmax(1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        s = score()
        v = Y[gv].gather(1, s[gv].topk(10, 1).indices)
        ideal = torch.stack([disc[:int(min(10, n))].sum() for n in Y[gv].sum(1)])
        q = float(((v * disc).sum(1)[ideal > 0] / ideal[ideal > 0]).mean())
        if q > best[0]:
            best, wait = (q, s.cpu().numpy().ravel(), ep), 0
        else:
            wait += 1
            if wait >= 8:
                break
    return (lambda _: best[1]), best[2]


if __name__ == "__main__":
    kind, folds = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
    fit, seeds = {"xgb": (fit_xgb, range(27, 30)), "cat": (fit_cat, range(27, 30)), "net": (fit_net, range(27, 32))}[kind]
    d = Data(); base = d.col(d.ft_cols())
    for f in folds:
        if (RES / f"{kind}_f{f}.npz").exists():
            continue
        t0 = time.time(); X = np.hstack([base, np.load(CACHE / f"prior_f{f}.npy")])
        held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS
        out, it = np.zeros(len(d.y)), []
        for s in seeds:
            pred, n = fit(d, X, ~held & ~inner, inner, s)
            out[held] += pct(d, np.asarray(pred(X), "float64"))[held] / len(seeds); it.append(n)
        np.savez(RES / f"{kind}_f{f}.npz", s=out)
        print(kind, f, X.shape, "vòng", it, round(time.time() - t0), "s", flush=True)
