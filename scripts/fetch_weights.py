"""Pull every checkpoint the app serves into the paths it expects, and verify each one.

    .venv/bin/python retinal-ai/fetch_weights.py            # fetch what is missing
    .venv/bin/python retinal-ai/fetch_weights.py --check    # report only, download nothing

Weights are deliberately NOT committed. The hosted app was deleted on 14 Aug 2026 to purge
patient-derived binaries from its git history; fetching at run time keeps this repository's
history clean by construction rather than by discipline. GitHub is also the wrong store for
them — a single fold is 87 MB, the comparison backbone 607 MB, and GitHub rejects any file
over 100 MB outright.

Expected SHA-256 digests come from the deployment manifests that sit beside the weights, so a
truncated or substituted download is caught here rather than in a silently wrong prediction.

NOT fetched here: results/comparison/retfound_dinov2_vitl14_backbone.pt. That file is the
frozen RETFound-DINOv2 ViT-L/14 backbone, whose upstream weights are gated and may not be
redistributed. Restore it from the teammate's rop_foundation package — see DEMO.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "Champ610/retinai-rop-weights"

# local path  ->  file name in the model repo
FILES = {
    "results/rop/weights.pth": "rop_screening_resnet50.pth",
    **{f"results/rop_staging_v3/dinov2_s42_fold{i}.pth": f"dinov2_s42_fold{i}.pth"
       for i in range(5)},
}
# manifests that record a sha256 per local path
MANIFESTS = ("results/rop_staging_v3/MANIFEST.json", "results/comparison/MANIFEST.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_digests() -> dict[str, str]:
    out: dict[str, str] = {}
    for m in MANIFESTS:
        p = ROOT / m
        if not p.is_file():
            continue
        data = json.loads(p.read_text())
        for entry in [*data.get("folds", []), *data.get("files", [])]:
            if entry.get("file") and entry.get("sha256"):
                out[entry["file"]] = entry["sha256"]
    return out


def main(check_only: bool) -> int:
    want = expected_digests()
    missing, bad, ok = [], [], []
    for local in FILES:
        p = ROOT / local
        if not p.is_file():
            missing.append(local)
        elif local in want and sha256(p) != want[local]:
            bad.append(local)
        else:
            ok.append(local)

    for label, items in (("present", ok), ("MISSING", missing), ("CORRUPT", bad)):
        for i in items:
            print(f"  [{label:>7}] {i}")

    if check_only or not (missing or bad):
        return 1 if (missing or bad) else 0

    from huggingface_hub import hf_hub_download
    for local in [*missing, *bad]:
        dest = ROOT / local
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy(hf_hub_download(REPO, FILES[local]), dest)
        except Exception as e:                                  # noqa: BLE001
            print(f"\n!! could not fetch {FILES[local]} from {REPO}: {type(e).__name__}: {e}")
            print("   If it is absent from the model repo, publish it first:")
            print("     .venv/bin/hf auth login")
            print("     .venv/bin/python scripts/publish_weights.py")
            return 1
        got = sha256(dest)
        if local in want and got != want[local]:
            print(f"\n!! {local} downloaded but its sha256 does not match the manifest.")
            return 1
        print(f"  [ fetched] {local} ({dest.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report status, download nothing")
    sys.exit(main(ap.parse_args().check))
