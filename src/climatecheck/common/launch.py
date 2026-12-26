"""Chạy một module của pipeline từ notebook: kiểm tra môi trường, chạy trong Python process mới, hiện kết quả.

Chỉ dùng thư viện chuẩn khi import, vì tệp này được nạp trong kernel trước khi cài thêm thư viện."""
import importlib.metadata as metadata
import json
import os
import shutil
import socket
import subprocess
import sys
import zipfile
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE_ROOT = Path(__file__).resolve().parents[2]
# Tên gói pip -> câu import dùng để thử trong process mới.
IMPORTS = {
    "transformers": "from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, "
                    "AutoModelForMaskedLM, AutoModelForSequenceClassification",
    "scikit-learn": "import sklearn", "faiss-cpu": "import faiss", "protobuf": "import google.protobuf",
    "sentencepiece": "import sentencepiece", "ijson": "import ijson", "lightgbm": "import lightgbm",
    "scipy": "import scipy.sparse", "pyarrow": "import pyarrow.parquet", "pandas": "import pandas", "safetensors": "import safetensors",
    "bitsandbytes": "import bitsandbytes", "accelerate": "import accelerate",
}


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def limits(package, names):
    """Ràng buộc phiên bản mà `package` đang cài đặt lên các gói `names`."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    if not installed(package):
        return []
    return [r for r in map(Requirement, metadata.requires(package) or [])
            if canonicalize_name(r.name) in names and (r.marker is None or r.marker.evaluate({"extra": ""}))]


def satisfied(requirement):
    version = installed(requirement.name)
    return version is not None and requirement.specifier.contains(version, prereleases=True)


def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", *args])


def online(host):
    try:
        socket.getaddrinfo(host, 443)
        return True
    except OSError:
        return False


def check_session(gpu):
    """Báo lỗi ngay nếu phiên Kaggle chưa bật GPU hoặc Internet."""
    if not (Path("/kaggle/input").is_dir() and sys.platform.startswith("linux")):
        return
    problems = []
    torch_version = installed("torch") or "chưa cài"
    if gpu and ("+cpu" in torch_version or not (shutil.which("nvidia-smi") or Path("/dev/nvidiactl").exists())):
        problems.append(f"Chưa bật GPU (torch {torch_version}): Settings → Accelerator → GPU T4 x2.")
    offline = [host for host in ("pypi.org", "huggingface.co") if not online(host)]
    if gpu and offline:
        problems.append(f"Không có Internet (không phân giải được {offline}): Settings → Internet → On.")
    if problems:
        raise RuntimeError("Phiên Kaggle chưa đúng cấu hình, sửa rồi chạy lại:\n- " + "\n- ".join(problems))


def prepare(requirements, gpu):
    """Giữ PyTorch, CUDA và NumPy của Kaggle; chỉ cài thư viện còn thiếu hoặc sai phiên bản. Không cần restart kernel."""
    from packaging.requirements import Requirement
    check_session(gpu)
    wanted = [Requirement(r) for r in requirements]
    hub = [r for client in ("gradio", "gradio-client", "diffusers") for r in limits(client, {"huggingface-hub"})]
    uses_hf = any(r.name == "transformers" for r in wanted)

    def unmet():
        return [str(r) for r in wanted + (hub + limits("transformers", {"huggingface-hub", "tokenizers"}) if uses_hf else [])
                if not satisfied(r)]

    if unmet():
        fixed = [f"{name}=={installed(name)}" for name in ("numpy", "torch") if installed(name)]
        pip("install", "-q", "--upgrade-strategy", "only-if-needed", *requirements, *(map(str, hub) if uses_hf else ()), *fixed)
        if unmet():
            raise RuntimeError(f"Thư viện chưa tương thích: {unmet()}")
    code = "\n".join(IMPORTS[r.name] for r in wanted)
    probe = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if probe.returncode and uses_hf and "encode_marked_chat" in probe.stderr:
        restore_transformers()
        probe = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if probe.returncode:
        raise RuntimeError(f"Import trong Python mới thất bại:\n{probe.stderr}")
    print("Môi trường sẵn sàng:", ", ".join(f"{n} {installed(n)}" for n in ["torch", *(r.name for r in wanted)] if installed(n)))


def restore_transformers():
    """Một số image Kaggle có bản transformers hỏng (thiếu encode_marked_chat): cài lại đúng phiên bản từ wheel chính thức."""
    version = installed("transformers")
    print(f"Khôi phục transformers {version} từ wheel chính thức.")
    with TemporaryDirectory() as folder:
        pip("download", "-q", "--no-deps", "--no-cache-dir", "--only-binary=:all:", "--dest", folder, f"transformers=={version}")
        wheel, = Path(folder).glob("transformers-*.whl")
        pip("uninstall", "-q", "-y", "transformers")
        pip("install", "-q", "--no-deps", str(wheel))


def run(module, config):
    """Chạy `python -m module` với CONFIG, vừa in vừa ghi log. Trả về WORK_DIR. Hết ngân sách thời gian không phải là lỗi."""
    work = Path(config.get("WORK_DIR", "/kaggle/working"))
    log_path = work / "logs" / f"{module.rsplit('.', 2)[-2]}-{module.rsplit('.', 1)[-1]}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = SOURCE_ROOT / "config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    env = os.environ | {"PYTHONPATH": str(SOURCE_ROOT), "CC27_CONFIG": str(config_path), "PYTHONIOENCODING": "utf-8",
                        "TOKENIZERS_PARALLELISM": "false"}
    process = subprocess.Popen([sys.executable, "-u", "-m", module], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)
    tail = deque(maxlen=60)
    try:
        with process.stdout as stream, log_path.open("w", encoding="utf-8") as log:
            for line in stream:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if "%|" not in line:
                    tail.append(line)
        code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if code == 3:
        print("\nDỪNG VÌ HẾT NGÂN SÁCH THỜI GIAN, không phải lỗi. Phần đã tính nằm trong output của notebook này.\n"
              "Save Version, gắn output đó làm Input của chính notebook này rồi chạy lại: phần đã xong được bỏ qua.")
    elif code:
        raise RuntimeError(f"{module} thất bại (exit code {code}). Log: {log_path}\n--- 60 dòng cuối ---\n{''.join(tail)}")
    else:
        for bundle in sorted(work.glob("submissions-cc27-*.zip"), key=lambda p: p.stat().st_mtime)[-1:]:
            with zipfile.ZipFile(bundle, "a", compression=zipfile.ZIP_DEFLATED) as archive:
                if "pipeline.log" not in archive.namelist():
                    archive.write(log_path, "pipeline.log")
    return work


def branch_table(work):
    """Recall trên train của mọi nhánh vừa xuất."""
    import pandas as pd
    rows = []
    for path in sorted((Path(work) / "branches").glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"nhánh": meta["retriever"], "số dòng": meta["rows"]}
                    | {f"{lang} {name}": value for lang, values in meta["recall_train"].items() for name, value in values.items()})
    return pd.DataFrame(rows)


def submission_table(work):
    """T1 và T2 out-of-fold của từng thí nghiệm trong manifest mới nhất (proxy trên train, không phải điểm Codabench)."""
    import pandas as pd
    found = sorted((Path(work) / "submissions").glob("manifest-*.json"), key=lambda p: p.stat().st_mtime)
    if not found:
        return "Chưa có manifest (phiên dừng trước bước xuất kết quả)."
    rows = []
    for name, r in json.loads(found[-1].read_text(encoding="utf-8"))["experiments"].items():
        rows.append({"thí nghiệm": name} | {f"T1 {lang}": v["mean"] for lang, v in r["t1_oof_A"].items() if v}
                    | {f"T2 {lang}": v["macro_f1"] for lang, v in r["t2_oof_e2e"].items() if v} | {"ZIP": (r["archive"] or {}).get("archive")})
    return pd.DataFrame(rows).round(4)
