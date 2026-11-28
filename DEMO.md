# Showing RetinAI — 5-minute runbook

This file is the end-to-end runbook: install the environment, restore the checkpoints, run the
app, compare both models on the same photograph, and adapt the comparison slot for your own
model. RETFound is the only comparison model. If its trained weights are unavailable, the app
still starts, identifies RETFound, and explains that it could not produce a score.

## One-time setup

Use Python 3.11 or newer. From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install huggingface_hub kaggle
```

Model checkpoints under `results/` are large and are **not** committed — GitHub rejects any
file over 100 MB, and the served ensemble alone is 437 MB. They live in a model repo instead.

**`./demo.sh` does all of this for you**: it creates the virtual environment if it is absent,
verifies every served checkpoint against its recorded SHA-256, re-downloads any that are
missing or corrupt, reports the comparison model, then starts the app and opens the browser.
`./demo.sh --check` runs the same verification and exits without starting anything.

The two groups differ in where they come from:

1. **Served model — fetched automatically.** `scripts/fetch_weights.py` pulls
   `results/rop/weights.pth` and the five DINOv2 folds from
   [`Champ610/retinai-rop-weights`](https://huggingface.co/Champ610/retinai-rop-weights) and
   checks each digest against `results/rop_staging_v3/MANIFEST.json`. If a weight is not in
   the model repo yet, publish it once with `.venv/bin/hf auth login` then
   `.venv/bin/python scripts/publish_weights.py`.
2. **RETFound comparison — restored by hand, on purpose.** It cannot be auto-fetched: its
   frozen backbone is the upstream RETFound-DINOv2 ViT-L/14, whose weights are **gated** and
   may not be redistributed. Unzip the teammate's `rop_foundation` package and run:

   ```bash
   .venv/bin/python scripts/deploy_comparison_weights.py \
     --source "$HOME/Downloads/rop_foundation - Copy (2)/outputs"
   ```

   That writes the shared 607 MB backbone, three LoRA adapter files, a provenance manifest and
   the seen-photo guard into `results/comparison/`. **The adapter files alone are not enough.**
   Verify the result: each source `best.pt` should match the `source_sha256` recorded in
   `results/comparison/MANIFEST.json`, and the rebuilt backbone should be
   `d6c751dfd558b2fd9b53a53fb3a155ab30dabeabf0c28bfae939968a185821c8`. If the package is
   unavailable, the app still runs and labels RETFound unavailable; it never invents or
   substitutes a prediction.

   > Deployment **overwrites** `MANIFEST.json` and `seen_photos.json`. Back both up first, and
   > include `data_clahe.npz` in the source folder — without it the data-overlap audit (the
   > record of which of our photos the comparison model trained on) is silently lost.

The comparison source run folders must be named
`retfound_dinov2_lora_final_mlp_img280_s42`,
`retfound_dinov2_lora_final_mlp_img280_s1`, and
`retfound_dinov2_lora_final_mlp_img280_s2`. Keep each directory's `best.pt` and `meta.json`
together. The source dataset file `data_clahe.npz` lets deployment build the photo-overlap
warnings; include it so the page can flag images used by either model.

## Start the app

```bash
./demo.sh
```

`demo.sh` creates the environment if needed, verifies and restores the base ROP checkpoint and
all five DINOv2 folds, then reports the comparison model and the seen-photo guard. RETFound
remains the only comparison model. If its backbone or adapters are missing, the app starts,
prints the restore command, and clearly labels its result panel as unavailable. Boot takes
~15–40s (five DINOv2 checkpoints load and warm up, plus RETFound when its weights are present,
and the image-quality gate), then the browser opens on **Screen**.
Everything runs on this laptop — no internet is needed after the weights are in place.

## The model

One model answers both questions on the page: **DINOv2 ViT-S/14, 5-fold ensemble, seed 42**
(arm B of the v3 protocol). Five networks, one per cross-validation fold, each grade the
photo into six ICROP classes (Normal, Stage 1, 2, 3, Stage 4/5, AP-ROP); their probabilities
are averaged. The stage is the top class; the ROP verdict is 1 − P(Normal) against a fixed
line. The configuration was fixed by the protocol before the new hospital was scored, and
the v4 rule (cleaner data, newer recipe) did not beat it, so B stayed.

## Pick the patient context first

`Preterm infant (NICU screening)` is mandatory. It is not a formality: the model is
trained only on preterm infants, and without routing an earlier model flagged **41 of 45
adult eyes** as ROP-positive. If someone asks "what stops it running on the wrong
patient?" — this is the answer, and the API returns 400 if the context is missing.

## Images that work

Upload from `test_images/`. Scored on this exact build (1 Nov 2026):

| file (`test_images/rop/`) | verdict | stage | any-ROP score |
|---|---|---|---|
| infant 043, session 01 frame 12 | **ROP Detected** | AP-ROP | 99.1% |
| infant 052, session 04 frame 2 | No ROP, *needs human review* | Stage 1 | 98.3% (line 98.94%) |
| infant 031, session 05 frame 5 | No ROP, *needs human review* | Stage 1 | 85.8% |

The last two show the review flag: the most likely stage is a disease stage but the score
stays under the screening line, so the page says "needs human review" instead of a clean
negative. That is the behaviour to point at.

**No ROP** — `test_images/normal_infant/`: infant 119 session 03 frame 11 (11.5%, Normal) ·
infant 087 session 02 frame 4 (14.5%, Normal)

> The source corpus ships each image named `<id>_<sex>_GA<weeks>_BW<grams>_PA<days>_…`, and
> sex + gestational age + birth weight is a re-identifying quasi-identifier set for a named
> NICU cohort. Every demo image was renamed to `<prefix>_<id>_D<device>_S<serie>_<frame>.jpg`
> on 21 Nov 2026, so `infant 043, session 01 frame 12` above is `rop_043_D1_S01_12.jpg`.
> `tests/test_repo_guards.py::test_no_clinical_record_identifiers_in_tracked_filenames`
> enforces this on every tracked path.

**Do not open live** (known misses on this set): the ROP folder's infants 019 (session 04),
020, 025 and 026 (all called Normal), and normal infant 071 session 04 frame 2 (Stage 1).

**Whole-eye mode:** upload 1–16 photos of one eye with OD/OS. The eye gets the most severe
stage across its photos; the heatmap is drawn for the photo that drove it.

## Measured on the 34 bundled images — read the caveat first

**These images are not evidence.** All 20 normal images and 6 of the 14 ROP images are
byte-identical to images in the ensemble's cross-validation pool, so each was in the
training data of four of the five networks. They demonstrate behaviour, not accuracy.

| | screening verdict correct | stage correct (Normal vs any stage) |
|---|---|---|
| ROP present | 1 / 14 | 7 / 14 |
| No ROP | 20 / 20 | 19 / 20 |

The ROP misses are the more mature, heavier infants (GA 33–39, BW 1700–3600 g) with milder
disease; the hits are GA 24–26. Even so, the screening line flags only 1 of the 14 ROP
photos on its own. That is the single-photo weakness measured at the new hospital below,
and the reason to use whole-eye mode. Say this before you're asked.

## Numbers to quote

All from the new hospital's development half (a hospital the models never trained on),
eye level, this exact ensemble. The locked half is still unopened.

- **230 eyes: QWK 0.752, accuracy 63.9%, macro-F1 0.568.** The five single checkpoints
  range QWK 0.745–0.774, so the ensemble is about as good as one network. It is served for
  stability, not as an improvement.
- Screening line **0.9894** on 1 − P(Normal): the pre-registered cross-validation operating
  point (largest threshold keeping out-of-fold any-ROP sensitivity ≥ 0.90; specificity
  0.996 there).
- At the new hospital that line caught **66% of eyes with any ROP** and **92% of eyes with
  stage 3 or worse**, with **no false alarms** on the 50 normal eyes. A single photograph
  caught only **31%** of ROP images. It under-calls mild ROP: a negative means "not
  flagged", not "healthy".
- Scores are not probabilities: calibration error (ECE) **0.144** at the new hospital.
- Two models were **retired** on the way here. The ResNet50 screening head flagged **all
  663** images at the new hospital, every healthy eye included. The EfficientNet model's
  threshold could not be carried over: on this ensemble it would flag every one of the 150
  normal images. Retiring both is the strongest thing in the project — it shows the audits
  were real.
- The contribution is measurement, not architecture: the ViTs tie the EfficientNet on the
  protocol's cross-validation rule.

## The one page

Since 7 Nov 2026 the app is a single page at `/`: upload, verdict, stage, Grad-CAM, PDF
download, whole-eye mode, and both model details at the foot. The dashboard, history, about,
gallery and diseases pages are gone with the old design.

**Comparison panel.** Beside the served model's stage, the page shows a second model's stage and
an agree / disagree mark when RETFound-DINOv2 + LoRA is loaded. If its trained backbone or
adapters are missing, the result panel names RETFound and says it was not run; there is no
EfficientNet substitute or comparison score. Neither RETFound nor any comparison model makes
the verdict or supplies the Grad-CAM or PDF; those stay with the served DINOv2 ensemble. RETFound
covers Normal through Stage 3; Stage 4/5 and AP-ROP are outside its class set. The seen-photo
guard (`results/comparison/seen_photos.json`) warns when an uploaded photo belongs to the project
data. With RETFound, this includes its photo-level split overlap; use new photos for a meaningful
demo. Model scores are not a clinical result.

## Try your own images or model

To try your own photograph, open the local page, select **Preterm infant (NICU screening)**,
upload one fundus image, and choose **Analyze**. For an eye-level result, upload several views
of the same eye and select OD or OS. Use images that neither model trained or tested on; the
seen-photo message appears below the result. The bundled `test_images/` are only for checking
that the interface works, not for measuring model quality. This is a local research demo, not
for patient care.

To compare a model you trained yourself, the current deploy script is specific to the RETFound
checkpoint format. A different architecture needs a small inference adapter:

1. Train and evaluate your model separately. Save the model weights, class order, input size,
   normalization, and preprocessing with the checkpoint. Split by infant/patient, not photo;
   never report performance on photos used in training or model selection.
2. In `webapp/comparison.py`, add a loader and predictor that accept a PIL RGB image and apply
   exactly the same preprocessing used during training. Return the fields the page renders:
   `model`, `prediction`, `scores` (class name to percent), `any_rop_probability`,
   `n_members`, `credit`, `note`, and `agreement`.
3. Map the two models' class labels before comparing them. The existing helper supports Normal
   and Stages 1–3 for the comparator; extend it if your model has a different task or label set.
   Do not compare classes that do not mean the same thing.
4. Register your loader from `Registry` in `webapp/inference.py`. Keep the comparison output
   display-only: do not let it change the ROP verdict, Grad-CAM, or PDF. Update the model card
   in `webapp/templates/screen.html` if the architecture or validation caveats change.
5. Add hashes for your model's training and test photos to the seen-photo table so the app
   warns on reused images. Start the app with `./demo.sh` after the required file checks in that
   script reflect your new checkpoint paths.

The training workflow for RetinAI experiments is in `kaggle_kernels/README.md`; training is
intended for a Kaggle GPU. The local comparison page only performs inference.

## If it will not start

```bash
.venv/bin/python scripts/deploy_rop_v3_weights.py   # copy the five DINOv2 checkpoints
.venv/bin/python retinal-ai/fetch_weights.py        # historical routing/gate checkpoints
.venv/bin/python scripts/deploy_comparison_weights.py --source "$HOME/Downloads/rop_foundation/outputs"
tail -20 /tmp/retinai-demo.log
```

If deployment reports a missing source checkpoint, restore the matching source files described
under **One-time setup** first. Without the DINOv2 folds the served model cannot run. Without
the RETFound backbone the app still starts, but it clearly reports that RETFound was not run and
shows no second-model score.
