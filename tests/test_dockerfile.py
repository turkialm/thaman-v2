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
    pins = dict(re.findall(r"^([a-z_\-]+)(?:\[[^\]]*\])?==(\S+)", (ROOT / "requirements.in").read_text(), re.M))
    for lib in ("xgboost", "lightgbm", "catboost", "scikit-learn", "numpy", "pandas", "shap"):
        assert md.version(lib) == pins[lib], f"{lib} {md.version(lib)} != requirements.in {pins[lib]}"
    lock = (ROOT / "requirements.txt").read_text()
    for lib, v in pins.items():
        assert f"{lib}=={v}" in lock.replace("huggingface-hub", "huggingface_hub"), f"requirements.txt lock is stale for {lib}"
