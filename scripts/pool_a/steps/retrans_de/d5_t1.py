"""T1 OOF của mt2_de trên pool A. python d5_t1.py <base|main|sep|cfull> <fold> [seed đầu, mặc định 27] (5 seed).
base: "thêm rẻ" (mt2), chỉ để đối chiếu với điểm đã lưu; main: cùng 84 cột, dòng DE dùng bản dịch DE thứ hai; sep: 19 cột riêng; cfull: main + BGE/NLI."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
from common import *
mode, f = sys.argv[1], int(sys.argv[2]); s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 27; t0 = time.time(); d = Data(); base = d.col(d.ft_cols()); ar = np.repeat(d.is_ar, POOL_K)
kind = "full" if mode == "cfull" else "cheap"; N = base.copy(); N[ar] = np.load(CACHE / f"F_claude_{kind}.npy"); ch = [i for i in range(N.shape[1]) if not np.array_equal(N[:, i], base[:, i], equal_nan=True)]
P0 = np.load(CACHE / f"prior_f{f}.npy"); P = np.load(CACHE / f"prior_claude_f{f}.npy").copy(); parts = [base, P0]
if mode != "base":
    M, Q = N.copy(), P.copy(); M[~ar] = np.load(OUTC / f"F_claude_{kind}.npy"); Q[~ar] = np.load(OUTC / f"prior_claude_f{f}.npy")[~ar]; assert np.array_equal(M[ar], N[ar], equal_nan=True)
parts += [N[:, ch], P] if mode in ("base", "sep") else [M[:, ch], Q]
if mode == "sep": parts += [M[:, ch], Q]
X = np.hstack(parts); del base, N, parts
held, inner = d.fold == f, d.fold == (f + 1) % N_FOLDS; ltr = np.zeros(len(d.y)); it = []
for s in range(s0, s0 + 5):
    m = fit_lgbm(d, X, d.y, ~held & ~inner, inner, s); it.append(m.best_iteration); ltr[held] += pct(d, m.predict(X, num_iteration=m.best_iteration, num_threads=THREADS))[held] / 5
m, Z = fit_logreg(X, d.y, ~held); lr = np.zeros(len(d.y)); lr[held] = m.decision_function(Z)[held]
np.savez(OUTC / f"t1_{mode}_{s0}_f{f}.npz", ltr=ltr, lr=lr); print(mode, s0, f, X.shape, it, round(time.time() - t0), "s")
