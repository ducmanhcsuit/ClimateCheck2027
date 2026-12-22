"""Notebook 07 · Adaptive Retrieval Agent: với từng claim, LLM quyết định đã đủ bằng chứng hay cần tìm thêm.

Vòng lặp của một claim:
  1. Đọc   : LLM chấm P(abstract có bằng chứng ủng hộ hoặc bác bỏ claim) cho các abstract đầu bảng chưa đọc.
  2. Quyết : đủ ENOUGH abstract có P >= THRESHOLD thì dừng ("đủ bằng chứng").
  3. Tìm   : chưa đủ thì LLM viết truy vấn mới dựa trên những gì đã đọc, rồi tìm lại bằng BM25 và dense.
Agent không thấy nhãn. Claim train và test đi qua đúng một quy trình.

Đầu ra: pools/E5.parquet (pool gốc của agent + ứng viên tìm thêm) và pools/E5_control.parquet (cùng tổng số ứng viên thêm nhưng
chia đều, không có agent). Muốn nói agent có ích thì E5 phải hơn E5_control, vì chỉ riêng việc thêm ứng viên đã làm tăng recall."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..common.contract import read_branches, write_branch
from ..common.encoders import encode_queries, find_vectors, rrf_merge, search
from ..common.llm import generate, yes_probability
from ..common.metrics import claim_recall, mean_by_lang, paired_delta, show_delta
from ..common.models import devices, signature
from ..common.settings import find_inputs, load_settings, run_main, write_json
from ..common.shared import LANGUAGES, load_shared
from ..retrieval.generative import CLAIM, LANG_NAME, lines
from ..retrieval.lexical import Fts5Index
from .pooling import extend, read_pool, write_pool

DEFAULTS = dict(
    BASE_POOL="E4",        # pool của notebook 06 mà agent bắt đầu từ đó
    MAX_ROUNDS=2,          # số lần được tìm thêm
    READ=5,                # số abstract LLM đọc mỗi vòng
    ENOUGH=2, THRESHOLD=0.5,
    N_QUERIES=3,
    SEARCH_DEPTH=200,      # độ sâu mỗi truy vấn mới
    ADD=60,                # tối đa số ứng viên thêm vào pool cho claim cần tìm thêm
    ENCODERS=["jina", "qwen", "e5"],  # dùng encoder đầu tiên có sẵn vector corpus (output notebook 02); không có thì chỉ dùng BM25
    ENCODER_OVERRIDES={},
    DOC_CHARS=1800,        # số ký tự abstract đưa vào prompt
    LLM_BATCH=8,
    ANSWERS=["Yes", "No"],
)
READ_PROMPT = CLAIM + ("Abstract:\n{document}\n\nDoes this abstract report evidence that supports or contradicts the claim? "
                       "Merely sharing a topic is not enough. Answer with one word: Yes or No.")
QUERY_PROMPT = CLAIM + ("A first search did not return enough evidence for or against this claim.\n"
                        "Papers judged relevant:\n{good}\nPapers judged off-target:\n{bad}\nQueries already tried:\n{tried}\n\n"
                        "Write {n} new English search queries that would find scientific abstracts directly testing the claim. "
                        "Do not repeat the queries already tried. Use other terminology than the off-target papers, name the measured variables and the mechanism. "
                        "Output one query per line, without numbering.")


def read_fused(cfg, shared, name):
    found = find_inputs(cfg, f"fusion/fused-{name}.parquet")
    if len(found) != 1:
        raise FileNotFoundError(f"Cần đúng một tệp fusion/fused-{name}.parquet (output notebook 06); tìm thấy: {[str(p) for p in found]}")
    return {(r["lang"], r["claim_id"]): [shared.row_of[a] for a in r["abstract_ids"]] for r in pq.read_table(found[0]).to_pylist()}


def make_search(cfg, shared):
    """Hàm tìm kiếm [(claim, [truy vấn])] -> {claim: dòng corpus}, gộp BM25 và dense bằng RRF."""
    bm25 = Fts5Index(cfg, shared)
    folders = {name: find_vectors(cfg, shared, name) for name in cfg.ENCODERS}
    encoder = next((n for n, f in folders.items() if f), None)
    print(f"Công cụ tìm thêm: BM25 + {encoder or 'không có dense (chưa gắn vector của notebook 02)'}", flush=True)

    def run(requests):
        flat = [(k, q) for k, queries in requests for q in queries]
        rankings = {k: [] for k, _ in requests}
        for (k, _), (full, _) in zip(flat, bm25.query_many([q for _, q in flat], cfg.SEARCH_DEPTH)):
            rankings[k].append(full[0])
        if encoder and flat:
            rows, _ = search(cfg, folders[encoder], encode_queries(cfg, encoder, [q for _, q in flat]), cfg.SEARCH_DEPTH)
            for (k, _), found in zip(flat, rows):
                rankings[k].append(found)
        return {k: rrf_merge(r, cfg.SEARCH_DEPTH)[0] for k, r in rankings.items()}
    return run, encoder


def main():
    cfg = load_settings(**DEFAULTS)
    shared = load_shared(cfg)
    print("Thiết bị:", devices(cfg))
    parts, pool_meta = read_pool(cfg, shared, cfg.BASE_POOL)
    pool = {k: parts["base"][k] + parts["fusion"][k] for k in shared.keys}
    before = [("base", parts["base"]), ("fusion", parts["fusion"])]
    fused = read_fused(cfg, shared, cfg.BASE_POOL)
    find_more, encoder = make_search(cfg, shared)
    prompt_of = lambda k: dict(lang=LANG_NAME[k[0]], claim=shared.claims[k], english=shared.english[k])
    read = {k: {} for k in shared.keys}      # claim -> {dòng corpus: P(có bằng chứng)}
    queries = {k: [] for k in shared.keys}
    extra = {k: [] for k in shared.keys}     # danh sách hạng của từng lần tìm thêm
    rounds = {k: 0 for k in shared.keys}
    out_of_ideas = set()                     # claim mà LLM chỉ lặp lại truy vấn cũ: dừng tìm

    def enough(k):
        return sum(p >= cfg.THRESHOLD for p in read[k].values()) >= cfg.ENOUGH

    def read_top(step, reading):
        pairs = [(k, i) for k, rows in reading.items() for i in rows]
        prompts = [READ_PROMPT.format(**prompt_of(k), document=shared.documents[i][:cfg.DOC_CHARS]) for k, i in pairs]
        for (k, i), p in zip(pairs, yes_probability(cfg, f"agent-read{step}", prompts, cfg.LLM_BATCH, tuple(cfg.ANSWERS))):
            read[k][i] = p

    read_top(0, {k: fused[k][:cfg.READ] for k in shared.keys})
    sufficient_at_start = {k for k in shared.keys if enough(k)}
    for step in range(1, cfg.MAX_ROUNDS + 1):
        active = [k for k in shared.keys if not enough(k) and k not in out_of_ideas]
        print(f"Vòng {step}: {len(active)}/{len(shared.keys)} claim cần tìm thêm", flush=True)
        if not active:
            break

        def titles(k, good):
            found = [shared.titles[i] or shared.documents[i][:100] for i, p in read[k].items() if (p >= cfg.THRESHOLD) == good]
            return "\n".join(f"- {t}" for t in found[:5]) or "- (none)"

        prompts = [QUERY_PROMPT.format(**prompt_of(k), good=titles(k, True), bad=titles(k, False), n=cfg.N_QUERIES,
                                       tried="\n".join(f"- {q}" for q in queries[k]) or "- (none)") for k in active]
        written = dict(zip(active, (lines(t, cfg.N_QUERIES) for t in generate(cfg, f"agent-query{step}", prompts, 120, cfg.LLM_BATCH))))
        written = {k: [q for q in found if q not in queries[k]] for k, found in written.items()}
        out_of_ideas |= {k for k in active if step > 1 and not written[k]}
        active = [k for k in active if k not in out_of_ideas]
        found = find_more([(k, written[k] or [shared.english[k]]) for k in active])
        for k in active:
            rounds[k] += 1
            queries[k] += written[k]
            extra[k].append(found[k])
        # Chỉ đọc abstract chưa đọc; ưu tiên kết quả tìm được ở vòng này.
        read_top(step, {k: [i for i in found[k] if i not in read[k]][:cfg.READ] for k in active})

    searched = [k for k in shared.keys if rounds[k]]
    merged = {k: rrf_merge(extra[k], cfg.DEPTH) if extra[k] else ([], []) for k in shared.keys}
    write_branch(cfg, shared, "agent", "agent", merged, allow_empty=True, llm=signature(cfg, "llm"), encoder=encoder, base_pool=cfg.BASE_POOL)
    added = {}
    for k in shared.keys:
        known, good = set(pool[k]), [i for i, p in sorted(read[k].items(), key=lambda t: -t[1]) if p >= cfg.THRESHOLD]
        # Abstract LLM đã đọc và thấy có bằng chứng được giữ trước, sau đó tới thứ hạng của lần tìm thêm.
        order = list(dict.fromkeys([i for i in good if i in set(merged[k][0])] + [int(i) for i in merged[k][0]]))
        added[k] = [i for i in order if i not in known][:cfg.ADD] if rounds[k] else []
    write_pool(cfg, shared, "E5", [*before, ("agent", added)], branches=pool_meta["branches"] + ["agent"], base_pool=cfg.BASE_POOL)

    # Đối chứng: cùng tổng số ứng viên thêm trong từng split, chia đều cho mọi claim, lấy tiếp theo thứ hạng fusion.
    branches, _ = read_branches(cfg, shared)
    used = [b for b in pool_meta["branches"] if b in branches]
    if len(used) != len(pool_meta["branches"]):
        raise FileNotFoundError(f"Cần gắn lại output của các nhánh {sorted(set(pool_meta['branches']) - set(used))} để dựng pool đối chứng.")
    budget, control_size = {}, {}
    for split, keys in (("train", shared.train), ("test", shared.test)):
        total = sum(len(added[k]) for k in keys)
        for j, k in enumerate(keys):
            budget[k] = total // len(keys) + (j < total % len(keys))
        control_size[split] = total / len(keys)
    control = extend(shared, branches, used, pool, fused, lambda k: budget[k])
    write_pool(cfg, shared, "E5_control", [*before, ("fusion", control)], branches=used, base_pool=cfg.BASE_POOL)

    recall = {cfg.BASE_POOL: claim_recall(shared, pool), "E5": claim_recall(shared, {k: pool[k] + added[k] for k in shared.keys}),
              "E5_control": claim_recall(shared, {k: pool[k] + control[k] for k in shared.keys})}
    compare = {f"E5 - {cfg.BASE_POOL}": paired_delta(recall["E5"], recall[cfg.BASE_POOL], cfg.SEED),
               "E5 - E5_control": paired_delta(recall["E5"], recall["E5_control"], cfg.SEED)}
    for name, values in recall.items():
        print(f"{name:<11} recall pool " + " ".join(f"{l} {v:.4f}" for l, v in mean_by_lang(values).items()))
    for name, delta in compare.items():
        print(f"{name}: {show_delta(delta)}")
    (cfg.WORK_DIR / "fusion").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        "lang": [k[0] for k in shared.keys], "claim_id": [k[1] for k in shared.keys], "split": [shared.split[k] for k in shared.keys],
        "rounds": [rounds[k] for k in shared.keys], "sufficient": [enough(k) for k in shared.keys], "added": [len(added[k]) for k in shared.keys],
        "queries": [queries[k] for k in shared.keys], "read_abstracts": [[int(shared.doc_ids[i]) for i in read[k]] for k in shared.keys],
        "read_probability": [list(read[k].values()) for k in shared.keys]}), cfg.WORK_DIR / "fusion" / "agent_decisions.parquet")
    write_json(cfg.WORK_DIR / "fusion" / "agent_report.json", {
        "shared_key": shared.key, "run_id": cfg.RUN_ID, "llm": signature(cfg, "llm"), "encoder": encoder,
        "settings": {n: getattr(cfg, n) for n in DEFAULTS if n != "ENCODER_OVERRIDES"},
        "share_searched": {f"{s}/{l}": float(np.mean([rounds[k] > 0 for k in keys if k[0] == l])) for s, keys in
                           (("train", shared.train), ("test", shared.test)) for l in LANGUAGES},
        "sufficient_at_start": len(sufficient_at_start), "searched": len(searched), "stopped_repeating": len(out_of_ideas), "sufficient_at_end": sum(enough(k) for k in shared.keys),
        "mean_added": control_size, "recall": {n: mean_by_lang(v) for n, v in recall.items()}, "compare": compare})


if __name__ == "__main__":
    run_main(main)
