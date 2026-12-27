from pathlib import Path as _P
_R=_P(__file__).resolve().parents[3]
import importlib.util as _u
_s=_u.spec_from_file_location("common_ar",_R / "scripts/pool_a/common.py"); _m=_u.module_from_spec(_s); _s.loader.exec_module(_m)
globals().update({k:v for k,v in vars(_m).items() if not k.startswith("__")})
OUTC=_R / "outputs/ceiling/retrans_de/cache"
