"""Ghép 4 đợt dịch thành ar_claude.json và kiểm định dạng: đủ 780 dòng, đúng thứ tự, không rỗng, số liệu khớp câu gốc.
Không đọc nhãn, bản tiếng Đức hay bản NLLB."""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).parent
ids, src = json.load(open(H / "ar_ids.json")), (H / "ar_src.txt").read_text(encoding="utf-8").splitlines()
rows = [l for i in range(1, 5) for l in (H / f"tr_{i}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(ids) == len(src) == len(rows) == 780, (len(ids), len(src), len(rows))
tr = []
for n, line in enumerate(rows, 1):
    k, t = line.split("|", 1)
    assert int(k) == n and t.strip(), (n, line[:60])
    tr.append(" ".join(t.split()))
json.dump([["ar", c, t] for c, t in zip(ids, tr)], open(H / "ar_claude.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)

# số trong câu gốc phải còn trong bản dịch (chữ số Ả Rập đổi sang Latin; dấu thập phân "," và "٫" đổi thành ".")
digits = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")
num = lambda s: sorted(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", s).replace(",", ".")))  # noqa: E731
bad = [(i + 1, num(s.translate(digits)), num(t)) for i, (s, t) in enumerate(zip(src, tr)) if num(s.translate(digits)) != num(t)]
print("claim có tập số khác nhau:", len(bad))
for i, a, b in bad:
    print(i, a, b, "|", src[i - 1][:110], "|", tr[i - 1][:110])
tags = [(i + 1, s.count("#"), t.count("#")) for i, (s, t) in enumerate(zip(src, tr)) if s.count("#") != t.count("#")]
print("số hashtag khác nhau:", tags)
print("độ dài TB (từ):", round(sum(len(t.split()) for t in tr) / len(tr), 1), "· xem 3 dòng:", tr[:3])
