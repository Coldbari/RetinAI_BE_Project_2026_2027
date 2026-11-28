#!/usr/bin/env bash
# One command to put the demo on screen:  ./demo.sh
#
# Sets up the environment if it is missing, restores any served checkpoint that has gone
# astray, reports the comparison model, then starts the app and opens it once it answers.
# Boot takes ~15s: the served ensemble and the RETFound comparison both load into memory.
#
#   PORT=5003 ./demo.sh     run on another port
#   ./demo.sh --check       verify everything and exit without starting
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-5002}"
PY=".venv/bin/python"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

say() { printf '\n\033[1m%s\033[0m\n' "$1"; }

# ── 1. environment ───────────────────────────────────────────────────────────
if [ ! -x "$PY" ]; then
  say "No .venv yet — creating it (one time, a few minutes)"
  python3 -m venv .venv
  "$PY" -m pip install --upgrade pip --quiet
  "$PY" -m pip install -r requirements.txt --quiet
  "$PY" -m pip install huggingface_hub --quiet
fi
"$PY" - <<'EOF' || { echo "!! dependencies incomplete: $PY -m pip install -r requirements.txt"; exit 1; }
import importlib.util as u, sys
missing = [m for m in ("torch", "timm", "flask", "cv2", "PIL", "numpy") if u.find_spec(m) is None]
sys.exit(1 if missing else 0)
EOF

# ── 2. served model: the screening verdict and the ICROP stage ───────────────
say "Served model — DINOv2 ViT-S/14, 5-fold ensemble"
if ! "$PY" scripts/fetch_weights.py --check >/dev/null 2>&1; then
  echo "  some checkpoints are missing or corrupt; fetching from the model repo..."
  "$PY" scripts/fetch_weights.py || {
    echo "!! could not restore the served checkpoints. See DEMO.md."; exit 1; }
else
  "$PY" scripts/fetch_weights.py --check
fi

# ── 3. comparison model: a second opinion, never a decision ─────────────────
# RETFound's upstream weights are gated and cannot be redistributed, so this one is restored
# from the teammate's package rather than downloaded. Absent, the app still runs and says so.
say "Comparison model — RETFound-DINOv2 ViT-L/14 + LoRA"
BB="results/comparison/retfound_dinov2_vitl14_backbone.pt"
retfound_ready=1
for w in "$BB" results/comparison/adapters_s42.pt results/comparison/adapters_s1.pt \
         results/comparison/adapters_s2.pt results/comparison/seen_photos.json; do
  [ -f "$w" ] || { retfound_ready=0; echo "  missing: $w"; }
done
if [ "$retfound_ready" -eq 1 ]; then
  echo "  [present] backbone + 3 seed adapters + seen-photo guard"
else
  cat <<'MSG'
  RETFound will show as unavailable and no comparison score will be produced.
  To restore it, unzip the teammate's package and run:
    .venv/bin/python scripts/deploy_comparison_weights.py \
      --source "$HOME/Downloads/rop_foundation - Copy (2)/outputs"
  The source zip lives in the shared Drive as "rop_foundation - Copy (2).zip" (7.44 GB).
MSG
fi

if [ "$CHECK_ONLY" -eq 1 ]; then say "Check complete — not starting the app."; exit 0; fi

# ── 4. run ───────────────────────────────────────────────────────────────────
lsof -ti:"$PORT" | xargs kill 2>/dev/null || true
sleep 1

say "Starting RetinAI on :$PORT"
PORT="$PORT" $PY webapp/app.py > /tmp/retinai-demo.log 2>&1 &
APP=$!
trap 'kill $APP 2>/dev/null || true' EXIT INT TERM

for _ in $(seq 1 90); do
  if curl -sf -o /dev/null "http://127.0.0.1:$PORT/"; then
    echo "ready -> http://127.0.0.1:$PORT"
    command -v open >/dev/null && open "http://127.0.0.1:$PORT/"
    grep -E '^\[webapp\]' /tmp/retinai-demo.log | sed 's/^/  /'
    cat <<MSG

  Demo images (upload from the Screen page, context = Preterm infant):
    test_images/rop/              Ostrava DG1 — "ROP present" under the old binary
                                  convention; DG1 is ICROP stage 0, which neither
                                  model has a class for. Outside every split.
    test_images/normal_infant/    Ostrava DG0 — no ROP. Outside every split.

  Ctrl-C to stop.
MSG
    wait $APP
    exit 0
  fi
  sleep 1
done

echo "!! did not come up — last lines of /tmp/retinai-demo.log:"; tail -20 /tmp/retinai-demo.log
exit 1
