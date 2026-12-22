"""Rút ngẫu nhiên (seed 27) ví dụ lỗi OOF của v4_ens, kèm văn bản claim AR/DE và abstract.

python -X utf8 scripts/paper/pick_examples.py <thư mục có oof_gold-*.parquet> <file .md ra>
File ra chứa văn bản của dataset nên để trong outputs/ (gitignore), không commit.
"""
import sys
from pathlib import Path

import pandas as pd

NEI, EACH, CUT = "Not Enough Information", 8, 500
source, target = Path(sys.argv[1]), Path(sys.argv[2])
gold = pd.read_parquet(sorted(source.glob("oof_gold-*.parquet"))[0])
gold = gold[gold["experiment"] == "v4_ens"]
train = {lang: pd.read_parquet(f"data/raw/claims/{lang}/train.parquet") for lang in ("ar", "de")}
claims = {lang: t.drop_duplicates("claim_id").set_index("claim_id")["claim"] for lang, t in train.items()}
abstracts = train["ar"].drop_duplicates("abstract_id").set_index("abstract_id")["abstract"]

wide = gold.pivot(index=["claim_id", "abstract_id"], columns="lang", values=["rank", "label", "gold"])
rank = {lang: wide["rank"][lang].astype("Float64").fillna(9999) for lang in ("ar", "de")}
truth = wide["gold"]["ar"]
hit = {lang: rank[lang] <= 10 for lang in rank}
both = hit["ar"] & hit["de"]
label = {lang: wide["label"][lang] for lang in rank}
groups = {
    "Gold S/R: DE trong top 10, AR ngoài pool": (truth != NEI) & hit["de"] & (rank["ar"] == 9999),
    "Gold S/R: AR trong top 10, DE ngoài pool": (truth != NEI) & hit["ar"] & (rank["de"] == 9999),
    "Gold S/R: cả hai ngôn ngữ đều ngoài pool": (truth != NEI) & (rank["ar"] == 9999) & (rank["de"] == 9999),
    "Gold NEI bị đoán Supports ở cả hai ngôn ngữ": (truth == NEI) & both & (label["ar"] == "Supports") & (label["de"] == "Supports"),
    "Gold Refutes bị đoán Supports (AR hoặc DE)": (truth == "Refutes") & both & ((label["ar"] == "Supports") | (label["de"] == "Supports")),
}
show = lambda r: "ngoài pool" if r == 9999 else f"hạng {int(r)}"  # noqa: E731
out = ["# Ví dụ lỗi OOF của `v4_ens`", "",
       f"Nguồn: {source.as_posix()}. Mỗi nhóm rút ngẫu nhiên {EACH} cặp, seed 27. Không commit: chứa văn bản của dataset.", ""]
for title, mask in groups.items():
    found = wide[mask]
    out += [f"## {title} ({len(found)} cặp)", ""]
    for claim, abstract in found.sample(min(EACH, len(found)), random_state=27).index:
        key = (claim, abstract)
        text = " ".join(str(abstracts[abstract]).split())
        out += [f"**{claim} · abstract {abstract}** · gold {truth[key]} · "
                + " · ".join(f"{l.upper()} {show(rank[l][key])}, nhãn {label[l][key]}" for l in ("ar", "de")), "",
                f"- AR: {claims['ar'][claim]}", f"- DE: {claims['de'][claim]}",
                f"- Abstract: {text[:CUT]}{'…' if len(text) > CUT else ''}", ""]
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text("\n".join(out), encoding="utf-8")
print(target, {t: int(m.sum()) for t, m in groups.items()})
