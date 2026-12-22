# Run All sẽ tự tới đây: chạy toàn bộ stage trong một Python process sạch.
import subprocess
import sys
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

STAGE_ORDER = ['01_config', '02_imports', '03_data', '04_views', '05_retrieval', '06_pool', '07_scorers',
               '08_finetune_oof', '09_features', '10_experiments', '11_task2', '12_export']
if not globals().get("_CC_ENV_READY", False):
    raise RuntimeError("Hãy chạy cell chuẩn bị môi trường thành công trước khi chạy pipeline.")
missing = [name for name in STAGE_ORDER if name not in _CC_STAGES]
if missing:
    raise RuntimeError(f"Thiếu stage: {missing}. Hãy chọn Run All.")

RUNNER = (
    "import sys, time\n"
    "from pathlib import Path\n"
    "stage_root = Path(__file__).parent\n"
    f"stage_names = {STAGE_ORDER!r}\n"
    "STAGE_SECONDS = {}\n"
    "try:\n"
    "    for stage_name in stage_names:\n"
    "        print(f'\\n=== {stage_name} ===', flush=True)\n"
    "        stage_path = stage_root / (stage_name + '.py')\n"
    "        stage_start = time.perf_counter()\n"
    "        exec(compile(stage_path.read_text(encoding='utf-8'), str(stage_path), 'exec'), globals())\n"
    "        STAGE_SECONDS[stage_name] = round(time.perf_counter() - stage_start, 1)\n"
    "        print(f'[thời gian] {stage_name}: {STAGE_SECONDS[stage_name]}s', flush=True)\n"
    "except BaseException as exc:\n"
    "    if type(exc).__name__ == 'BudgetExceeded':\n"
    "        print(f'[ngân sách] {exc}', flush=True)\n"
    "        sys.exit(3)\n"
    "    raise\n"
)

working = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
log_path = working / "v4_logs" / "pipeline.log"
log_path.parent.mkdir(parents=True, exist_ok=True)
tail = deque(maxlen=80)
with TemporaryDirectory(prefix="climatecheck-v4-") as work:
    root = Path(work)
    for name in STAGE_ORDER:
        (root / f"{name}.py").write_text(_CC_STAGES[name], encoding="utf-8")
    script = root / "run_pipeline.py"
    script.write_text(RUNNER, encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-u", str(script)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)
    try:
        with process.stdout as stream, log_path.open("w", encoding="utf-8") as log_file:
            for line in stream:
                print(line, end="", flush=True)
                log_file.write(line)
                log_file.flush()
                if "%|" not in line:
                    tail.append(line)
        code = process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise

if code == 3:
    # Không raise để bản "Save Version" vẫn hoàn tất và giữ /kaggle/working/cc27-cache.
    print("\nDỪNG VÌ HẾT NGÂN SÁCH THỜI GIAN. Cache đã ghi nằm trong /kaggle/working/cc27-cache.\n"
          "Phiên sau: gắn output của phiên này làm Input, điền CACHE_IMPORT, chạy lại; phần đã xong sẽ được bỏ qua.")
elif code:
    raise RuntimeError(f"Pipeline thất bại (exit code {code}). Log: {log_path}\n--- 80 dòng cuối ---\n{''.join(tail)}")
else:
    print(f"\nHoàn tất. Log: {log_path}")
    # Thêm log vào gói tải về do 12_export tạo (submissions-<RUN_ID>.zip ở gốc thư mục làm việc).
    import zipfile
    bundles = sorted(working.glob("submissions-cc27-*.zip"), key=lambda p: p.stat().st_mtime)
    if bundles:
        with zipfile.ZipFile(bundles[-1], "a", compression=zipfile.ZIP_DEFLATED) as bundle:
            if "pipeline.log" not in bundle.namelist():
                bundle.write(log_path, "pipeline.log")
        print(f"Gói tải về: {bundles[-1]}")
