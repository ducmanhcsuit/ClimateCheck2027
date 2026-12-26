"""Notebook 10, bước 1: chạy lại RM3, SPLADE, ColBERTv2, jina và Qwen3-Embedding với bản dịch thứ hai của claim Ả Rập.

Dùng nguyên hàm main của notebook 01, 02, 04; chỉ thay văn bản truy vấn AR và thêm hậu tố "_mt2" vào tên nhánh. Claim DE giữ câu cũ,
để kiểm tra lượt này có tái lập được nhánh cũ. Nhánh đã có trong Input hoặc WORK_DIR thì bỏ qua."""
import hashlib
import json
from pathlib import Path

from ..common.contract import branch_meta, write_branch
from ..common.encoders import find_vectors
from ..common.settings import find_inputs, fingerprint, load_settings, run_main
from ..common.shared import load_shared
from . import colbert, dense, sparse

DEFAULTS = sparse.DEFAULTS | dense.DEFAULTS | colbert.DEFAULTS | dict(
    RETRIEVERS=["bm25_prf", "splade"], ENCODERS=["jina", "qwen"], VIEWS=["en"],
    MT2_FILE="",         # "": tệp đi kèm mã nguồn (rerank/data/claims_ar_mt2.json)
    ALLOW_ENCODE=False,  # True: chấp nhận mã hóa lại corpus khi thiếu vector (thêm vài giờ)
)


def use_second_translation(cfg, shared):
    data = json.loads(Path(cfg.MT2_FILE or Path(__file__).parents[1] / "rerank/data/claims_ar_mt2.json").read_text(encoding="utf-8"))
    texts = {("ar", q): t for q, t in data["texts"]}
    own = [k for k in shared.keys if k[0] == "ar"]
    if (set(texts) != set(own) or fingerprint(sorted([q, t] for q, t in data["texts"])) != data["texts_key"]
            or fingerprint(sorted([k[1], shared.claims[k]] for k in own)) != data["source_key"]):
        raise ValueError("Bản dịch AR thứ hai không khớp claim của notebook 00.")
    shared.english = shared.english | texts
    shared.key = hashlib.sha256(json.dumps([shared.key, data["texts_key"]]).encode()).hexdigest()  # không lẫn với nhánh và khối ColBERT cũ


def main():
    cfg = load_settings(**DEFAULTS)
    shared = load_shared(cfg)
    use_second_translation(cfg, shared)
    done = {p.stem for p in find_inputs(cfg, "branches/*_mt2.parquet") if (branch_meta(p) or {}).get("shared_key") == shared.key}
    print("Nhánh đã có:", sorted(done) or "chưa có", flush=True)
    cfg.RETRIEVERS = [r for r in cfg.RETRIEVERS if f"{r}_mt2" not in done]
    cfg.ENCODERS = [e for e in cfg.ENCODERS if f"{e}_en_mt2" not in done]
    absent = [e for e in cfg.ENCODERS if find_vectors(cfg, shared, e) is None]
    if absent and not cfg.ALLOW_ENCODE:
        raise FileNotFoundError(f"Thiếu vector corpus {absent} (vectors/<encoder>/ của output notebook 02). Gắn thêm, hoặc đặt ALLOW_ENCODE=True trong RETRIEVAL.")
    steps = [(sparse, cfg.RETRIEVERS), (dense, cfg.ENCODERS), (colbert, "colbertv2_mt2" not in done)]
    for module, needed in steps:
        if needed:
            module.load_settings, module.load_shared = lambda **_: cfg, lambda _: shared
            module.write_branch = lambda c, s, name, *args, **info: write_branch(c, s, f"{name}_mt2", *args, **info)
            module.main()


if __name__ == "__main__":
    run_main(main)
