"""V43 `lw27`: thêm thứ tự do Qwen3.6-27B xếp cả 20 bài (notebook 31) vào ranker của dlrel3, chỉ dùng CPU. Đăng ký trước: PROGRESS.md, 2026-12-31."""
from ..labeling.rel_blend import read_pairs  # noqa: F401
from .extra import main
from .run_mbrel import BORROWED, DATA_FILES, STAGES as _MBREL, summary  # noqa: F401

STAGES = tuple(x for s in _MBREL for x in {"mbrel_config": (s, "lw27_config"), "mbrel_table": ("lw27_table",)}.get(s, (s,)))

if __name__ == "__main__":
    main(STAGES)
