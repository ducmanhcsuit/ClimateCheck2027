"""T1 OOF. python r5_t1.py <tên> <F file | none> <replace|add> <view prior | none> <fold> ; mỗi fold một tệp, r6 gộp."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
from common import *
name, Ff, mode, pv, f = sys.argv[1:6]; f = int(f); t0 = time.time(); d = Data(); base = d.col(d.ft_cols()); ar = np.repeat(d.is_ar, POOL_K); prior = np.load(CACHE / f"prior_f{f}.npy")
if Ff != "none":
    N = base.copy(); N[ar] = np.load(CACHE / Ff); P = np.load(CACHE / f"prior_{pv}_f{f}.npy") if pv != "none" else prior
    if mode == "replace": X = np.hstack([N, P])
    else: ch = [i for i in range(N.shape[1]) if not np.array_equal(N[:, i], base[:, i], equal_nan=True)]; X = np.hstack([base, prior, N[:, ch], P])
else: X = np.hstack([base, prior])
del base; held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS; ltr = np.zeros(len(d.y)); it = []
for s in (32, 33, 34, 35, 36):
    m = fit_lgbm(d, X, d.y, ~held & ~inner, inner, s); it.append(m.best_iteration); ltr[held] += pct(d, m.predict(X, num_iteration=m.best_iteration, num_threads=THREADS))[held] / 5
m, Z = fit_logreg(X, d.y, ~held); lr = np.zeros(len(d.y)); lr[held] = m.decision_function(Z)[held]
np.savez(CACHE / f"t1_{name}_f{f}.npz", ltr=ltr, lr=lr); print(name, f, X.shape, it, round(time.time() - t0), "s")
