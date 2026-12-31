"""Notebook 28 · tạo gói nộp cho một thứ hạng đã chọn (dlrel, V37), bằng CPU: truy hồi và thứ hạng nền dựng lại từ output notebook 24, điểm lấy từ cache. PROGRESS.md, 2026-12-30."""
from ..labeling.rel_blend import read_pairs  # noqa: F401  để notebook mang theo module mà stage rel27_final_inputs dùng
from .extra import main
from .run_final_rel27 import DATA_FILES, STAGES as _GPU_STAGES

STAGES = tuple(x for s in _GPU_STAGES for x in {"rel27_final_config": ("rel27_final_config", "dlrel_final_config"), "retrieval": ("retrieval_replay",),
                                                "pool": ("pool", "replay_check"), "experiments": ("experiments_replay",), "task2": ("task2", "replay_labels_check")}.get(s, (s,)))
BORROWED = ("retrieval", "experiments")  # hai stage *_replay lấy lại hàm từ các tệp này

if __name__ == "__main__":
    main(STAGES)
