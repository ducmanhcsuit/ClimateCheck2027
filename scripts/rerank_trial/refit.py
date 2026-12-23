"""Học lại mốc (LightGBM 10 seed + logreg) có thêm 4 feature Nemotron. py -3.14 refit.py <fold,...> [none]
'none': không thêm feature, để đối chiếu với điểm mốc đã lưu."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "outputs/ceiling/retrans"))
from common import *  # noqa: E402,F403

sys.stdout.reconfigure(encoding="utf-8")
RES = ROOT / "outputs/rerank_trial"


def nemo_feats(d):
    z = np.load(RES / "nemo.npz"); S, R = z["S"].astype("float64"), z["R"]
    assert np.isfinite(S).all() and (d.g[R] == np.arange(d.G)[:, None]).all()
    rk = (-S).argsort(1, kind="stable").argsort(1) + 1.0
    F = np.full((len(d.y), 4), np.nan, "float32")
    F[R.ravel()] = np.stack([S, (S - S.mean(1, keepdims=True)) / (S.std(1, ddof=1, keepdims=True) + 1e-9), rk / S.shape[1], S.max(1, keepdims=True) - S], 2).reshape(-1, 4)
    return F


if __name__ == "__main__":
    plain = "none" in sys.argv
    d = Data(); base = d.col(d.ft_cols())
    if not plain:
        base = np.hstack([base, nemo_feats(d)])
    for f in map(int, sys.argv[1].split(",")):
        t0 = time.time(); X = np.hstack([base, np.load(CACHE / f"prior_f{f}.npy")]); held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS
        ltr, lr, it = np.zeros(len(d.y)), np.zeros(len(d.y)), []
        for s in range(27, 37):
            m = fit_lgbm(d, X, d.y, ~held & ~inner, inner, s); it.append(m.best_iteration)
            ltr[held] += pct(d, m.predict(X, num_iteration=m.best_iteration, num_threads=THREADS))[held] / 10
        m, Z = fit_logreg(X, d.y, ~held); lr[held] = m.decision_function(Z)[held]
        np.savez(RES / f"{'plain' if plain else 'nemo'}_f{f}.npz", ltr=ltr, lr=lr); print(f, X.shape, it, round(time.time() - t0), "s", flush=True)
