import importlib.metadata as metadata
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

# False: cho phép phiên không GPU (chỉ hợp lý khi mọi scorer đã có trong CACHE_IMPORT, chỉ chạy tầng CPU).
REQUIRE_GPU = True
_CC_ENV_READY = False


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def dependencies(package, names):
    return [req for req in map(Requirement, metadata.requires(package) or [])
            if canonicalize_name(req.name) in names
            and (req.marker is None or req.marker.evaluate())] if installed(package) else []


def satisfied(req):
    version = installed(req.name)
    return version is not None and req.specifier.contains(version, prereleases=True)


def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", *args])


def online(host):
    try:
        socket.getaddrinfo(host, 443)
        return True
    except OSError:
        return False


if Path("/kaggle/input").is_dir() and sys.platform.startswith("linux"):
    problems = []
    torch_version = installed("torch") or "chưa cài"
    if REQUIRE_GPU and ("+cpu" in torch_version or not (shutil.which("nvidia-smi") or Path("/dev/nvidiactl").exists())):
        problems.append(f"Chưa bật GPU (torch {torch_version}): Settings → Accelerator → GPU T4 x2.")
    offline = [host for host in ("pypi.org", "huggingface.co") if not online(host)]
    if offline:
        problems.append(f"Không có Internet (không phân giải được {offline}): Settings → Internet → On.")
    if problems:
        raise RuntimeError("Phiên Kaggle chưa đúng cấu hình, sửa rồi chạy lại:\n- " + "\n- ".join(problems))

requirements = [
    "transformers>=4.56.2,<6", "sentencepiece>=0.2,<1", "protobuf>=3.20",
    "faiss-cpu>=1.9,<2", "pyarrow>=14", "ijson>=3.2,<4",
    "lightgbm>=4,<5", "scikit-learn>=1.2", "pandas>=2",
]
hub_limits = [req for client in ("gradio", "gradio-client", "diffusers")
              for req in dependencies(client, {"huggingface-hub"})]
hf_limits = dependencies("transformers", {"huggingface-hub", "tokenizers"})
checks = [Requirement(spec) for spec in requirements] + hub_limits + hf_limits

if not all(satisfied(req) for req in checks):
    fixed = [f"{name}=={installed(name)}" for name in ("numpy", "torch") if installed(name)]
    pip("install", "--upgrade-strategy", "only-if-needed", *requirements, *map(str, hub_limits), *fixed)

checks = ([Requirement(spec) for spec in requirements] + hub_limits
          + dependencies("transformers", {"huggingface-hub", "tokenizers"}))
bad = [str(req) for req in checks if not satisfied(req)]
if bad:
    raise RuntimeError(f"Dependencies chưa tương thích: {bad}")

PROBE = """
import torch, numpy, faiss, ijson, pyarrow.parquet, sentencepiece, google.protobuf, lightgbm, sklearn, pandas
import transformers, tokenizers, huggingface_hub
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoModelForCausalLM
from transformers.models.nllb.tokenization_nllb import NllbTokenizer
print("IMPORT_OK", transformers.__version__, tokenizers.__version__, huggingface_hub.__version__, lightgbm.__version__)
"""


def fresh_probe():
    return subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True)


fresh = fresh_probe()
if fresh.returncode:
    if "encode_marked_chat" not in fresh.stderr:
        raise RuntimeError(f"Import trong Python mới thất bại:\n{fresh.stderr}")
    version = installed("transformers")
    print(f"Khôi phục Transformers {version} từ wheel chính thức.")
    with TemporaryDirectory() as wheel_dir:
        pip("download", "--no-deps", "--no-cache-dir", "--only-binary=:all:", "--dest", wheel_dir, f"transformers=={version}")
        wheels = list(Path(wheel_dir).glob("transformers-*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Không tìm thấy đúng một wheel Transformers: {wheels}")
        pip("uninstall", "-y", "transformers")
        pip("install", "--no-deps", str(wheels[0]))
    fresh = fresh_probe()
    if fresh.returncode:
        raise RuntimeError(f"Transformers vẫn lỗi sau khi cài lại:\n{fresh.stderr}")

print("Python mới:", fresh.stdout.strip())
_CC_ENV_READY = True
print("Environment preflight OK. Không cần restart kernel.")
