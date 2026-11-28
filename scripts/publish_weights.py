"""Publish the served checkpoints to the public model repo so a clean clone can fetch them.

    .venv/bin/hf auth login                      # once, needs write access to the repo
    .venv/bin/python scripts/publish_weights.py  # --dry-run to see what would upload

GitHub cannot hold these: it rejects any file over 100 MB, and the served ensemble alone is
437 MB. The model repo at Champ610/retinai-rop-weights is the durable store, and
retinal-ai/fetch_weights.py pulls from it by the same names.

DELIBERATELY NOT PUBLISHED
  results/comparison/retfound_dinov2_vitl14_backbone.pt
      The frozen RETFound-DINOv2 ViT-L/14 backbone. Its upstream weights
      (YukunZhou/RETFound_dinov2_meh) are gated and must not be redistributed, so re-hosting
      them here would breach that licence and defeat the gate. Restore it instead from the
      teammate's rop_foundation package, which deploy_comparison_weights.py rebuilds
      bit-exactly and checks against results/comparison/MANIFEST.json.
  results/comparison/adapters_s*.pt
      A teammate's trained LoRA adapters. Small enough to publish, but they are someone
      else's work and useless without the backbone above; ask before adding them.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "Champ610/retinai-rop-weights"
PHI = re.compile(r"\d+_[MF]_GA\d+_BW\d+")

UPLOADS = {
    "results/rop/weights.pth": "rop_screening_resnet50.pth",
    **{f"results/rop_staging_v3/dinov2_s42_fold{i}.pth": f"dinov2_s42_fold{i}.pth"
       for i in range(5)},
}


def main(dry_run: bool) -> int:
    plan = []
    for local, remote in UPLOADS.items():
        p = ROOT / local
        if not p.is_file():
            print(f"!! missing locally, cannot publish: {local}")
            return 1
        if PHI.search(local) or PHI.search(remote):
            print(f"!! refusing to publish a patient-encoded path: {local}")
            return 1
        plan.append((p, remote))
        print(f"  {local}  ->  {REPO}/{remote}  ({p.stat().st_size / 1e6:.0f} MB)")

    total = sum(p.stat().st_size for p, _ in plan) / 1e6
    print(f"\n{len(plan)} files, {total:.0f} MB total")
    if dry_run:
        print("dry run: nothing uploaded")
        return 0

    from huggingface_hub import HfApi
    api = HfApi()
    try:
        api.whoami()
    except Exception:                                           # noqa: BLE001
        print("!! not logged in. Run:  .venv/bin/hf auth login")
        return 1
    for p, remote in plan:
        api.upload_file(path_or_fileobj=str(p), path_in_repo=remote, repo_id=REPO,
                        repo_type="model")
        print(f"  uploaded {remote}")
    print(f"\ndone — a fresh clone can now run retinal-ai/fetch_weights.py")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    sys.exit(main(ap.parse_args().dry_run))
