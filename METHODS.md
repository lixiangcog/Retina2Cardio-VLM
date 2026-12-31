# Running Retina2Cardio-VLM

## Local models

- `BASE` points to a local Qwen3-VL-8B-Instruct directory with tokenizer and weights.
- `CFP` points to the original RETFound CFP MAE file. `OCTA` points to an aligned encoder export with normalized patch tokens.
- `ADAPTER` is a directory containing the PEFT adapter config, adapter weights and matching `retinal_bridge.pt`. Keep it paired with the encoders used in training. The previous text-Qwen3 adapter cannot be substituted.
- `REGISTRY` is a private JSON file describing the available tools and source checks. Use a fresh output directory per run. Keep image paths, receipts and episode outputs private.

The report decoder consumes external retinal embeddings in view order, with explicit role tokens. The frozen encoders produce 196 patches per 224 × 224 view. Independent CFP and OCTA projectors map them to the decoder width. The native vision pathway is used by the separate visual controller. Confirm participant, visit, eye and layer assignments before use. The workflow accepts raw or preprocessed images. All specialist calls use the original files. The program binds a selected role to the single supplied source hash and rejects conflicting hashes.

The default report path uses one GPU in BF16. Select physical devices with `--report-gpus 0 --tool-gpu 1`. The tools can share the report GPU if memory permits. With bitsandbytes installed, `--nf4` enables a reduced-memory test or training run. Record this setting with the checkpoint.

For the trained screening ablation, replace `--registry "$REGISTRY"` with `--no-tools` in the [single-case command](README.md#run-one-case).

## Native inference

`python -m retina2cardio.agent` sends the original views and role names through the native Qwen3-VL vision processor. It accepts a plain image request without clinical text, labels, existing measurements or teacher reports. This path does not load the retinal bridge or the screening adapter. Its output is an English research report. It cannot establish the performance of the trained screening model.

Build `request.json` with the [single-case command](README.md#run-one-case). For a free-text report without a CAD probability, use the local base model and trained specialists.

```bash
CUDA_VISIBLE_DEVICES=0 python -m retina2cardio.agent --base "$BASE" \
  --requests request.json --image-root images --registry "$REGISTRY" \
  --tool-gpu 1 --output live
python -m retina2cardio.verify_agent live --requests request.json \
  --image-root images --registry "$REGISTRY"
```

Read `live/1/episode.json` for the report, decisions and evidence.

Use a trusted local deployment and specify exactly one execution mode.

- `--tool-gpu 1` starts a fresh specialist process for each call. Supply a live registry without returned masks. Use the controller profiles `cfp_crop_recheck`, `octa_native_sam2` and `octa_faz_native_sam2` below as applicable. For older RetSAM deployments, `trained_CFP_implementation` points to a trusted training source tree with `package_root` and `utility_source_sha256`. The runtime checks the recorded implementation hashes and tool provenance before prediction.
- `--stored-masks` requires a separate registry containing per-source `returned_masks` with `tool_return_path` and `tool_return_sha256`. This mode verifies historical controller receipts and measures the stored masks again. It never counts as fresh segmentation.
- Set `CUDA_VISIBLE_DEVICES` for the report process. Both GPU lists accept comma-separated physical indices for sharding. Use `--nf4` to quantize the report base. Specialist controllers use NF4. Record device layout and precision when comparing results.

The model drafts observations, sees only functions with eligible views, and may request vessel or FAZ area. Every call returns a percentage of the analysis region or an inconclusive status. Each new decision sees earlier returns. The three-call limit is a ceiling. The final generation uses prose, with one sentence per cited result to allow automated checks. If a citation check fails, the model gets one revision with the original evidence. The raw first attempt and errors remain available. Unresolved errors fail the command.

Supply the same registry, root and ordered requests to `retina2cardio.verify_agent`. It checks the recorded call sequence, controller outputs, mask and ROI hashes, recomputed pixel fractions, view codes, citations and final text. It accepts a legitimate early stop, including a report with no measurements. Inspect the call and acceptance counts separately. Verification cannot establish mask anatomy, qualitative findings, clinical relevance or whether another run will choose the same tools. Keep all run directories private.

## Local checks

The first command runs an update on synthetic images using local base and retinal weights. It saves and reloads temporary parameters, checks the frozen reference and exercises short generation calls. It does not require the study adapter. The two specialist checks are optional.

```bash
python -m pip install -e '.[model,agent,graph]'
python tests/gpu_check.py --base "$BASE" --cfp "$CFP" --octa "$OCTA" --nf4
python tests/check_retsam.py "$RETSAM_RUNTIME"
PYTHONPATH="$OCTA_GRAPH_ROOT:$PYTHONPATH" python tests/check_graph.py
```

These checks cover execution, not disease discrimination or clinical report quality.

## Complete workflow

Run `python -m retina2cardio.workflow study.json` from a stable working directory. Keep the files and receipts in place. This example uses the S6 objective. Set the budget, number of GRPO epochs and threshold before evaluation.

```json
{
  "base": "weights/qwen3-vl", "cfp": "weights/retfound.pth",
  "image_root": "private/images", "registry": "private/registry.json",
  "images": "private/images.jsonl", "supervision": "private/train.jsonl",
  "test_labels": "private/test.jsonl", "output": "runs/study",
  "preprocessing": {"median": 3, "reflection": 245, "clip": 2.0},
  "align_epochs": 50, "sft_epochs": 5, "grpo_epochs": 1,
  "objective": "s6", "budget": 3, "threshold": 0.5, "seed": 0, "nf4": false
}
```

The preprocessing parameters are explicit implementation choices. Use JSON null for preprocessed views. Raw CFP uses median filtering, bright-pixel inpainting, gray-world balancing and green-channel CLAHE. OCTA uses median filtering and intensity normalization. Both paths then resize, scale and standardize. The adapter stores the settings.

1. Each imaging line contains only `participant_id`, `eye` (L/R), `split` (train/test) and `paths` (role to relative filename). Supply one case per participant. The loader rejects duplicate IDs and identical decoded pixels across views. For each row compute `input_source_key` with `retina2cardio.evidence.source_key(retina2cardio.request.build_request(root, paths))`. Image headers and eye assignments still need independent review.
2. The two supervision files both contain `participant_id`, `input_source_key`, `split` and integer `label` (0 or 1). Training also needs `reviewed: true`, a `draft` string, ordered `actions` and a final `report` object. Use the action and report schemas in [the registry example](tests/test_registry.py). Include an explicit finish action when stopping before the budget and tools are available. All teacher actions are replayed and the measurements must match the reviewed claims. For S6 include `questions` as a fixed list of source-bound acquisition actions. For S5 include `reference` on each training row and add `success_weight`, `diversity_weight` and `judge` with local `checkpoint` and Transformers `device_map` to the config. Reserve sufficient separate memory for the 30B judge.
3. Each training OCTA layer needs a QC-approved vessel prediction. The workflow derives density, median positive distance and skeleton length over the diagonal on a common mask. It adds FAZ area in mm² only if calibrated measurements exist. The same train-only encoder export feeds SFT and GRPO. Groups with constant reward are recorded and skipped. A run with zero updates fails.
4. Reload the final adapter and generate all held-out episodes before opening the labels. A missing, mismatched, malformed or truncated prediction stops scoring. The run writes `predictions.csv`, `metrics.json` and `complete.json`. Run `python -m retina2cardio.verify runs/study` to check the saved artifacts, action receipts, masks and checkpoint hashes, then recompute the group rewards and held-out metrics.
5. Evaluate a separate CFP-only or multimodal cohort with `python -m retina2cardio.external runs/study ROOT IMAGES REGISTRY LABELS OUTPUT`. Mark the new records as test and keep participant IDs unique across both cohorts. The command checks the original split and reuses the final model and threshold.

### Synthetic GPU checks

```bash
python tests/chain_gpu.py --base "$BASE" --cfp "$CFP" --work runs/phantoms
python -m retina2cardio.verify runs/phantoms/output
python tests/free_gpu.py runs/phantoms
python tests/free_gpu.py runs/phantoms --question
python tests/controller_gpu.py --actor "$BASE" --cfp_runtime "$RETSAM_RUNTIME" --work runs/control
python tests/controller_reload.py runs/control runs/control/reload
```

The first test uses three synthetic cases, stripe masks and real models. It trains one epoch of alignment and full-text SFT. For the eight GRPO samples and two held-out predictions it samples or selects model logits on a restricted menu and renders structured JSON. The independent free-generation test uses the reloaded adapter without that menu and fails if the output violates the contract. It may stop without calling a tool. Adding `--question` provides a single full-field SCP request, a JSON template and a neutral screening field for the phantom. The model must emit the action and fill in the returned number and citation in both the structured claim and report. This tests tool use and quotation only. Both free runs can fail with a lightly trained adapter. Controller tests use native sampling, synthetic annotations and frozen RetSAM. These short tests produce no clinical performance estimates. Keep all test artifacts separate from study weights.

## Standalone training stages

Use de-identified records and partition participants before sampling views. All manifest lines must have `"split": "train"`. Use one JSON object per line.

```bash
python -m retina2cardio.fit align --manifest align.jsonl --image-root images \
  --cfp "$CFP" --output aligned.pt
python -m retina2cardio.fit sft --manifest reports.jsonl --image-root images \
  --base "$BASE" --cfp "$CFP" --octa aligned.pt --output sft
```

For alignment, include `path`, `sha256`, `role` and `values` for each OCTA image. Use a fixed descriptor order and units. Use JSON null for missing measurements. Training statistics standardize each column, and a learned value fills missing entries. The symmetric loss compares 2N normalized embeddings, excludes the anchor and retains the paired positive. Defaults are 50 epochs, batch size 32, temperature 0.5 and learning rate 1e-4. A final singleton joins the preceding batch.

For supervised adaptation, include a `request` object from the request builder and an expert-reviewed teacher `episode` in the schema returned by `evidence.run_episode`. Retain the exact responses, states, source key, measurement receipts and masks. Each teacher turn can see only preceding evidence. The run updates the two projectors and rank-16 LoRA with scaling 32 for five epochs at 2e-5. A new report probability comes from the final JSON response. The SVC in `screening.py` is an independent legacy baseline.

### GRPO

Use `vl.VLPolicy(..., adapter="sft", train=True, sampling=True)` with AdamW at 1e-6. Keep the SFT reference and the bridge fixed. Collect eight trajectories with `training.sample_report_group`. Pass the same allowed (view role, target) pairs, a training-only `Supervision` object and a locked training source-key set to `training.report_grpo_step`. The optimizer normalizes within each group with sample standard deviation and 1e-6, clips ratios to [0.80, 1.28] and uses a KL coefficient of 0.005. Invalid or truncated report trajectories receive −1.

Two reward specifications use different meanings for the tool and consistency terms. Choose explicitly and log the choice. Use the objective recorded in the training configuration when resuming an experiment.

- `objective="s5"` uses 0.6 × (1 − squared probability error), 0.1 × mean format checks, **plus** 0.03 × tool reward and 0.3 × the **sum** of finding and abnormality F1. Specify `success_weight` and `diversity_weight`. Pass eight `reviews` from `report_rewards.review_findings` using a frozen local Qwen3-30B-A3B-Thinking JSON judge or independently recorded matches. It extracts and reviews each report independently and matches both directions. Full, partial and absent matches score 1, 0.5 and 0. Empty denominators score zero. The judge is separate from inference.
- `objective="s6"` uses 0.6 × the same probability reward, 0.3 × supported question coverage, a 0.1 validity bonus and **minus** 0.03 per call. Provide fixed, label-independent questions in action format before sampling. Exact supported measurements earn full credit, documented inconclusive controller attempts earn 0.25, and missing evidence earns zero.

The visual controller has its own optimizer. Use `segmentation.rewards.score` with an independently reset specialist for each action. Target grounding compares boxes and real masks. Correction measures quality change, point cost and the joint IoU/geometry stop criterion. Auxiliary scoring checks missed and extra regions. Feed groups of eight to `training.segmentation_grpo_step`, using 16 prompt groups per batch and learning rate 1e-6 (2e-5 for FAZ). Reference masks stay on the reward side.

### Visual controller

Use `python -m retina2cardio.controller controller.json` for each target. Supply `actor`, `output`, `tool_profile`, the profile's runtime paths and a `manifest` in the config. Each JSONL record has exactly `image`, `image_sha256`, `mask`, `mask_sha256`, `target`, `split` and `task`. Use verified independent binary annotations in the native image grid, split train and tasks TG, MC and AUX. The controller samples eight responses per prompt. The default batch is 16 prompt groups with a possible smaller final batch. An independently parseable action can earn task reward even if its format score is incomplete. Inference requires the complete format.

For a public holdout set, supply one record per source with split public_validation and task episode. Choose both acceptance and mean quality thresholds independently of CAD data. Run `python -m retina2cardio.validate_controller CHECKPOINT MANIFEST OUTPUT --min-acceptance A --min-quality Q`. Unaccepted masks contribute zero. The registry checks the promotion receipt, public validation digest, controller adapter and specialist provenance. The synthetic test checkpoint is ineligible.

## Specialists and provenance

The registry maps `tools` keys such as `CFP:optic_disc`, `CFP:retinal_vessels`, `OCTA:retinal_vessels` and `OCTA:faz` to entries with a `profile` and a `source_qc` mapping. Each image SHA-256 maps to `eligible`, `receipt` and `receipt_sha256`. The receipt contains a `reviews` array binding each approved target to its source. See [the tested example](tests/test_registry.py).

- RetSAM profiles `cfp_crop_recheck` and `cfp_disc_crop_recheck` require the verified runtime and target controller. Original checkpoint-based profiles also require `actor`, `policy_checkpoint`, `promotion_receipt` and matching deployment metadata. See [the loader](retina2cardio/tools.py).
- For an externally generated SAM-OCTA vessel prediction, use `octa_vessel_export`. Supply a same-grid binary prediction and model identifier in the signed-off review. For `octa_graph_faz`, expose the upstream `faz_segmentation` module on PYTHONPATH. This path consumes a verified prediction and does not train or invoke SAM-OCTA. The older `octa_native_sam2` and `octa_faz_native_sam2` controllers are separate alternatives.
- Only SCP and DCP permit FAZ requests. When available, bind a valid field using `valid_field_path` and `valid_field_sha256`. Only a verified full scan with `full_scan_verified` and `scan_mm` (width, height) enables an auxiliary FAZ area in mm². Pixel metrics and the mask history remain available. A successful execution alone cannot establish anatomical accuracy.

## Held-out evaluation

Use one row per participant, with columns `participant_id,label,screening_probability`. Keep labels outside inference and fix the decision threshold in advance. For example, if the prespecified threshold was 0.5, run `python -m retina2cardio.evaluate predictions.csv --threshold 0.5`. The command returns the confusion matrix and seven metrics without intermediate rounding. It does not resample patients or estimate confidence intervals.


## Report evaluation

Install `pip install -e '.[evaluation]'` and run `python -m retina2cardio.review RUN MANIFEST OUTPUT --bert MODEL --layers N` with a local BERT checkpoint. Each JSONL row pairs `participant_id`, `input_source_key`, `report_sha256` (UTF-8 report string) and an independent `reference`. Include all test cases. ROUGE-L is LCS F1 over case-folded alphanumeric words and individual Han characters. BERTScore uses F1 without IDF or baseline rescaling. Overlength reports fail explicitly.

For a clinician-reviewed subset omit both BERT switches and replace `reference` with `votes` containing CU1–CU5 and C1–C6. Each entry holds three independent votes. The [category definitions](retina2cardio/review.py) follow the paper. Supply a clinician's conservative decision in `adjudicated` for any three-way tie. Agreement uses the three original votes. The summary reports counts and Fleiss' kappa separately for appropriateness and grounding because the rating scales differ.
