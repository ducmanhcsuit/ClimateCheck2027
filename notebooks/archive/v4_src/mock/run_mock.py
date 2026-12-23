"""Chạy notebook v4 trên mock. Cách dùng: python run_mock.py <root> <work_subdir> <views> <budget_hours> [experiments]"""
import json
import os
import re
import sys
from pathlib import Path

src = Path(__file__).resolve().parent.parent  # notebooks/v4_src
root = Path(sys.argv[1]).resolve()
work = root / sys.argv[2]
views = sys.argv[3].split(",")
budget = float(sys.argv[4])
exps = sys.argv[5] if len(sys.argv) > 5 else "list(EXPERIMENTS)"
models = root / "models"
local = {r: str(models / d) for r, d in (("mt_nllb600", "mt"), ("mt_nllb13", "mt"), ("llm", "llm"), ("llm_t2", "llm"), ("dense", "dense"),
                                        ("rank", "rank"), ("rank_en", "rank_en"), ("qwen", "qwen"), ("qwen_ft", os.environ.get("MOCK_QWEN_FT", "qwen")), ("nli", "nli"))}
overrides = {
    "INPUT_ROOT": f'Path(r"{root / "input"}")', "WORK_DIR": f'Path(r"{work}")', "EXPECTED_CORPUS": "3000",
    "EXPECTED_TEST_PER_LANGUAGE": "12", "BRANCH_K": "60", "POOL_K": "40", "QWEN_POOL": "15", "NLI_POOL": "10",
    "FT_POOL": "20", "FT_NEG_RANKS": "(5, 40)", "SHARD_CLAIMS": "8", "BLOCK_SIZE": "1000",
    "CACHE_IMPORT": repr(sys.argv[6].split(",")) if len(sys.argv) > 6 else "[]",
    "LOCAL_MODELS": repr(local), "VIEWS": repr(views), "TIME_BUDGET_HOURS": repr(budget), "RUN_EXPERIMENTS": exps,
    "PRIOR_KNN": "5",
}
# Cờ v4 thêm qua biến môi trường, ví dụ V4_OVERRIDES='{"POOL_EXT_K": "55", "NN_POOL_CLAIMS": "3", "STAGE1": "True"}'
import os
overrides.update(json.loads(os.environ.get("V4_OVERRIDES", "{}")))
stages = {}
for path in sorted(src.glob("[01]*.py")):
    text = path.read_text(encoding="utf-8")
    head, body = text.split("\n", 1)
    assert head.startswith("%%cc_stage "), path
    stages[head.split()[1]] = body
cfg = stages["01_config"]
for name, value in overrides.items():
    cfg, n = re.subn(rf"^{name} = .*$", lambda m: f"{name} = {value}", cfg, count=1, flags=re.M)
    assert n == 1, name
stages["01_config"] = cfg.replace("RUN_EXPERIMENTS = list(EXPERIMENTS)\n", "") if False else cfg
# RUN_EXPERIMENTS gốc trải trên 2 dòng: bỏ dòng tiếp nối còn sót.
stages["01_config"] = re.sub(r'^RUN_EXPERIMENTS = (.*)\n\s+"ltr_no_ret", "logreg_all"\]\n', r"RUN_EXPERIMENTS = \1\n",
                             stages["01_config"], flags=re.M)
# Mock thay model dịch bằng cache dịch đồng nhất (claim giữ nguyên); mã dịch NLLB giống v2 đã chạy trên Kaggle.
inject = '''
for _role in [r for r in MODELS if r.startswith("mt_")]:
    _p = CACHE_DIR / ("translations-" + fingerprint([model_ids[_role], MT_LANG, list(claims.items()), "beam3-v1"]) + ".json")
    if not _p.exists():
        _p.write_text(json.dumps([[*k, v] for k, v in claims.items()], ensure_ascii=False))
'''
marker = "model_ids = {role: model_signature(role) for role in MODELS}\n"
assert marker in stages["04_views"]
stages["04_views"] = stages["04_views"].replace(marker, marker + inject)
# MOCK_DEVICES=2: hai luồng CPU như hai GPU, để bắt lỗi tranh chấp giữa các luồng.
if os.environ.get("MOCK_DEVICES"):
    assert stages["02_imports"].count('or ["cpu"]') == 1
    stages["02_imports"] = stages["02_imports"].replace('or ["cpu"]', f'or ["cpu"] * {int(os.environ["MOCK_DEVICES"])}')
for name, body in stages.items():
    compile(body, name, "exec")
runner = (src / "runner.py").read_text(encoding="utf-8").replace('Path("/kaggle/working")', f'Path(r"{work}")')
work.mkdir(parents=True, exist_ok=True)
import os
os.chdir(work.parent)
g = {"_CC_STAGES": stages, "_CC_ENV_READY": True, "__name__": "__main__"}
exec(compile(runner, "runner", "exec"), g)
