"""V45 `dl50`: thêm điểm DeBERTa-v3-large cho top 50 (notebook 32) vào ranker của dlrel3 và xếp lại trong 50 bài, chỉ dùng CPU. Đăng ký trước: PROGRESS.md, 2026-12-31."""
from ..labeling.rel_blend import read_pairs  # noqa: F401
from .extra import main
from .run_mbrel import BORROWED, DATA_FILES, STAGES as _MBREL, summary  # noqa: F401

STAGES = tuple(x for s in _MBREL for x in {"mbrel_config": (s, "dl50_config"), "mbrel_table": ("dl50_table",), "mbrel_rule": (s, "dl50_rule")}.get(s, (s,)))

if __name__ == "__main__":
    main(STAGES)
