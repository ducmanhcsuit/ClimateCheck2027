"""judged_bias, bước 2: mở khóa sau khi tệp điểm đã có sha256, ghi docs/paper/data/judged_bias_ratings.csv và tính phép so đã đăng ký.
    py -3.14 scripts/judged_bias/analyze.py

Đăng ký trước: PROGRESS.md, 2026-12-25. Q − M ghép cặp theo claim, bootstrap 10.000 lần, CI 90%."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8")
OUT, CSV = ROOT / "outputs/judged_bias", ROOT / "docs/paper/data/judged_bias_ratings.csv"
SHA_KEY = "5696135257e5db3919c372ca5bda9f4b269ee3578a83825f6dce7e90dc5b7c4d"
SHA_RATINGS = "e765c39dd341faff4ad698406389fd8c1f81d3d02e21374f1cb7149a37a1096f"
N, SEED = 10_000, 27


def load():
    raw = (OUT / "ratings.txt").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA_RATINGS, "tệp điểm đã đổi sau khi khóa"
    key = pl.read_parquet(OUT / "key.parquet")
    assert hashlib.sha256("\n".join(",".join(map(str, r)) for r in key.rows()).encode()).hexdigest() == SHA_KEY, "khóa đã đổi"
    label = {}
    for line in raw.decode().splitlines():
        first, *parts = line.split()
        for i, x in enumerate("".join(parts), int(first)):
            assert i not in label and x in "SRN"
            label[i] = x
    assert sorted(label) == key["item"].to_list()
    return key.with_columns(pl.col("item").replace_strict(label).alias("label"))


def boot(x, rng, level):
    """Trung bình của x và CI, lấy lại mẫu theo hàng (mỗi hàng là một claim)."""
    x = np.asarray(x, dtype="float64")
    b = x[rng.integers(0, len(x), (N, len(x)))].mean(1)
    return [round(float(v), 4) for v in (x.mean(), *np.percentile(b, [50 - level / 2, 50 + level / 2]))]


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    d = load()
    d.write_csv(CSV)
    d = d.with_columns(pl.col("label").is_in(["S", "R"]).cast(pl.Float64).alias("yes"))
    out = {"tỷ lệ S/R": {g: boot(x["yes"], rng, 95) + [len(x)] for (g,), x in d.group_by("group", maintain_order=True)},
           "nhãn": {g: dict(x["label"].value_counts().rows()) for (g,), x in d.group_by("group", maintain_order=True)}}
    gold = out["tỷ lệ S/R"]["gold_SR"][0] - out["tỷ lệ S/R"]["gold_NEI"][0]
    out["kiểm soát chất lượng"] = {"gold S/R − gold NEI": round(gold, 4), "đạt": gold >= 0.15}
    w = d.filter(pl.col("group").is_in(["M", "Q"])).pivot("group", index=["lang", "claim_id"], values="yes").sort("lang", "claim_id")
    assert len(w) == 300 and w.null_count().sum_horizontal().item() == 0
    w = w.with_columns((pl.col("Q") - pl.col("M")).alias("diff"))
    mean, lo, hi = boot(w["diff"], rng, 90)
    verdict = "ĐẠT" if lo > -0.10 else "KHÔNG ĐẠT" if hi < 0 else "KHÔNG KẾT LUẬN"
    out["phép so chính, Q − M, CI 90%"] = {"hiệu": [mean, lo, hi], "kết luận": verdict, "Q liên quan hơn": lo > 0, "Q kém hơn chút ít": verdict == "ĐẠT" and hi < 0}
    out["mô tả"] = {
        "CI 95%": boot(w["diff"], rng, 95),
        "theo ngôn ngữ, CI 90%": {l: boot(w.filter(pl.col("lang") == l)["diff"], rng, 90) for l in ("ar", "de")},
        "bảng 2x2 (M, Q)": {f"{int(m)}{int(q)}": n for m, q, n in w.group_by("M", "Q").len().sort("M", "Q").rows()},
        "theo nửa đề": {h: {g: round(x.filter(pl.col("group") == g)["yes"].mean(), 4) for g in ("M", "Q", "gold_SR", "gold_NEI")}
                        for h, x in (("1–340", d.filter(pl.col("item") <= 340)), ("341–680", d.filter(pl.col("item") > 340)))},
        "gold theo ngôn ngữ": {f"{g} {l}": round(x["yes"].mean(), 4) for (g, l), x in d.filter(pl.col("group").str.starts_with("gold")).group_by("group", "lang", maintain_order=True)}}
    (ROOT / "scripts/judged_bias/results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
