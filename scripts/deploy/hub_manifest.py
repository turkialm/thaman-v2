"""
hub_manifest.py
===============
Writes models/hub_manifest.json: sha256 (or size, for small non-LFS files) of every hub file in
download_models.FILES at the pinned HUB_REVISION. tests/test_ledger_guards.py (L-27) hashes the local
copies against it, so a local model or data file that differs from what the Space downloads fails a test
instead of silently making localhost and the Space disagree.

  python scripts/deploy/hub_manifest.py          # after every hub upload + HUB_REVISION bump
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from huggingface_hub import HfApi
    import download_models as D
    info = HfApi().model_info(D.REPO_ID, revision=D.HUB_REVISION, files_metadata=True)
    rem = {s.rfilename: s for s in info.siblings}
    files = {}
    for p in D.FILES:
        s = rem[p]
        files[p] = {"sha256": s.lfs.sha256} if s.lfs else {"size": s.size}
    out = ROOT / "models/hub_manifest.json"
    out.write_text(json.dumps({"hub_revision": D.HUB_REVISION, "files": files}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}: {len(files)} files at {D.HUB_REVISION[:8]}")


if __name__ == "__main__":
    main()
