"""The Space image only contains what the Dockerfile COPYs: every local module the API imports must be there."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_every_imported_models_module_is_copied():
    copied = {m.group(1) for m in re.finditer(r"^COPY\s+(\S+)", (ROOT / "Dockerfile").read_text(), re.M)}
    src = "".join(p.read_text(encoding="utf-8") for p in [*(ROOT / "api").glob("*.py"), *(ROOT / "models").glob("*.py")])
    for mod in set(re.findall(r"from models\.(\w+) import", src)):
        path = f"models/{mod}.py"
        assert path in copied or "models/" in copied, f"Dockerfile does not COPY {path} (live Space would 500)"


def test_model_libraries_match_the_lock():
    """Pickled models must be served by the library versions they were tested with (requirements.in pins)."""
    import importlib.metadata as md
    lines = re.findall(r"^([a-z_\-]+)(?:\[[^\]]*\])?==(\S+)(.*)$", (ROOT / "requirements.in").read_text(), re.M)
    pins = {n: v for n, v, mark in lines if "darwin" not in mark}          # what the Linux lock must contain
    local = {("xgboost" if n == "xgboost-cpu" else n): v for n, v, _ in lines}

    def installed(lib):
        # On Linux (the Space, CI) XGBoost is installed as the xgboost-cpu distribution, not xgboost.
        try:
            return md.version(lib)
        except md.PackageNotFoundError:
            if lib == "xgboost":
                return md.version("xgboost-cpu")
            raise

    for lib in ("xgboost", "lightgbm", "catboost", "scikit-learn", "numpy", "pandas", "shap"):
        assert installed(lib) == local[lib], f"{lib} {installed(lib)} != requirements.in {local[lib]}"
    lock = (ROOT / "requirements.txt").read_text()
    for lib, v in pins.items():
        assert f"{lib}=={v}" in lock.replace("huggingface-hub", "huggingface_hub"), f"requirements.txt lock is stale for {lib}"
