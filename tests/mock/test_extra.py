"""Kiểm tra notebook 09 và 10. Không tham số: chỉ phần dùng số liệu thật (công thức cổng, prompt). Có tham số: thêm output mock của run_extra.py.
    py -3.14 tests/mock/test_extra.py [<root mock> <lượt gate> <lượt rel> <lượt br> <lượt 08 làm mốc>]"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/llm_gate"))
source = (REPO / "src/climatecheck/rerank/stages/rel_gate.py").read_text(encoding="utf-8")
rows = json.loads((REPO / "src/climatecheck/rerank/data/llm_gate_pairs.json").read_text(encoding="utf-8"))

# 1. Công thức cổng phải cho lại đúng hai kết quả đã công bố trong PROGRESS.md.
space = {"defaultdict": defaultdict, "np": np, "REL_GATE_MIN": .60, "REL_GATE_LOW": .55}
exec(source[source.index("def gate_result"):source.index("def rel_gate()")], space)
for name, want in (("llm_gate_ratings", (.6025, .553, .653, True)), ("llm_gate_ratings_qwen35_9b", (.530, .470, .585, False))):
    table = pd.read_csv(REPO / f"docs/paper/data/{name}.csv")
    score = {(r["lang"], r["claim_id"], int(r["abstract_id"])): r for r in table.to_dict("records")} if "abstract_id" in table else None
    column = "score" if "score" in table else "expected"
    got = space["gate_result"](rows, [score[l, q, a][column] for l, q, a, _ in rows] if score else table.sort_values("item")[column].tolist())
    assert abs(got["win"] - want[0]) < 6e-4 and np.allclose(got["ci90"], want[1:3], atol=6e-4) and got["passed"] == want[3], (name, got)
    print(f"{name}: {got['win']:.4f} {np.round(got['ci90'], 3).tolist()} đạt={got['passed']}, khớp PROGRESS.md")

# 2. Prompt và cách cắt abstract trùng lượt chấm trên máy (scripts/llm_gate/local_llm.py), từng ký tự.
import local_llm  # noqa: E402
batches = REPO / "outputs/llm_gate"
if (batches / "batch_01.md").is_file():
    import pyarrow.parquet as pq
    shared = REPO / "outputs/v5_local/00/shared"
    claims = {(r["lang"], r["claim_id"]): r["claim"] for r in pq.read_table(shared / "claims.parquet", columns=["lang", "claim_id", "claim"]).to_pylist()}
    mt2 = dict(json.loads((REPO / "src/climatecheck/rerank/data/claims_ar_mt2.json").read_text(encoding="utf-8"))["texts"])
    wanted = sorted({a for *_, a, _ in rows})
    text = {r["abstract_id"]: r["document"] for r in pq.read_table(shared / "corpus.parquet", columns=["abstract_id", "document"], filters=[("abstract_id", "in", wanted)]).to_pylist()}
    space = {"claims": claims, "documents": text, "VIEW_TEXT": {"mt2": {("ar", q): t for q, t in mt2.items()}}}
    exec(source[source.index("REL_SYSTEM"):source.index("REL_COLUMNS")], space)
    exec(source[source.index("def rel_prompt"):source.index("def rel_batch")], space)
    items = local_llm.items()
    differ = [i for i, (l, q, a, _) in enumerate(rows, 1) if space["rel_prompt"]((l, q), a) != local_llm.PROMPT.format(claim=items[i][0].strip(), abstract=items[i][1].strip())]
    assert space["REL_SYSTEM"] == local_llm.SYSTEM and not differ, (len(differ), differ[:5])
    print("400 prompt trùng từng ký tự với lượt chấm trên máy")
if len(sys.argv) == 1:
    sys.exit(print("ĐẠT (phần số liệu thật)"))

root = Path(sys.argv[1]).resolve()
gate, rel, br = (root / n / "output" for n in sys.argv[2:5])
manifest = lambda out: json.loads(next((out / "submissions").glob("manifest-*.json")).read_text(encoding="utf-8"))  # noqa: E731
old = manifest(root / sys.argv[5] / "output/08")["experiments"]


def rule_t1(new, base, lang):
    a, b = (m["per_claim_t1_A"] for m in (new, base))
    return np.mean([a[k] - b[k] for k in a if k.startswith(lang)])


# 3. Cổng không đạt: dừng sạch, có tệp điểm, không có manifest hay ZIP.
assert list((gate / "submissions").glob("rel_gate-*.json")) and not list((gate / "submissions").glob("manifest-*")) and not list(gate.glob("*.zip"))
print("cổng không đạt: dừng sạch")
for name, out in (("mlft_rel", rel), ("mlft_br", br)):
    m = manifest(out)
    E, rule = m["experiments"], m["validation"][f"{name}_rule"]
    assert {"mt2", "mt2_de", "ltr_mlft", "logreg_mlft", "mlft"} <= set(E) & set(old) and rule["base"] == "mlft"
    for n in set(E) & set(old):  # thí nghiệm chung phải trùng notebook 08
        assert E[n]["per_claim_t1_A"] == old[n]["per_claim_t1_A"] and E[n]["t2_oof_e2e"] == old[n]["t2_oof_e2e"], n
    extra = set(E[f"ltr_{name}"]["info"]["features"]) - set(E["ltr_mlft"]["info"]["features"])
    assert set(E["ltr_mlft"]["info"]["features"]) < set(E[f"ltr_{name}"]["info"]["features"]) and len(extra) == {"mlft_rel": 4, "mlft_br": 15}[name], sorted(extra)
    assert E[name]["per_claim_t1_A"] != E["mlft"]["per_claim_t1_A"]
    delta = rule["delta"] if name == "mlft_rel" else {"ar": rule["ar_delta"], "de": rule["de_delta"]}
    assert all(abs(delta[l] - rule_t1(E[name], E["mlft"], l)) < 2e-5 for l in ("ar", "de"))
    if name == "mlft_rel":
        assert rule["accepted"] == (rule["gate_passed"] and rule["avg_ci95"][0] > 0 and min(delta["ar"], delta["de"]) >= -.003)
    else:
        assert rule["accepted"] == (rule["ar_ci95"][0] > 0 and delta["de"] >= -.003)
    print(f"{name}: {len(set(E) & set(old))} thí nghiệm chung trùng notebook 08; thêm {len(extra)} cột; quy tắc khớp phép tính lại")
F = pd.read_parquet(br / "v5_store/features.parquet")
de, pairs = F["lang"] == "de", {"bm25_prf": "bm25_prf", "splade": "splade", "colbertv2": "colbertv2", "jina_en": "jina_en", "qwen_en": "qwen_en"}
for b, o in pairs.items():
    for part in ("rank", "score", "gap"):
        new, was = F[f"mt2br_{b}__{part}"], F[f"br_{o}__{part}"]
        assert new[de].equals(was[de].rename(new.name)) and not new[~de].equals(was[~de].rename(new.name)), (b, part)
print("mt2_br: dòng DE chép đúng nhánh cũ, dòng AR khác\nĐẠT")
