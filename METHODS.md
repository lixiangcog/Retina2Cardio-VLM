# Running Retina2Cardio-VLM

## Local models

- `BASE` points to a local Qwen3-VL-8B-Instruct directory with tokenizer and weights.
- `CFP` points to the original RETFound CFP MAE file. `OCTA` points to an aligned encoder export with normalized patch tokens.
- `ADAPTER` is a directory containing the PEFT adapter config, adapter weights and matching `retinal_bridge.pt`. Keep it paired with the encoders used in training. The previous text-Qwen3 adapter cannot be substituted.
- `REGISTRY` is a private JSON file describing the available tools and source checks. Use a fresh output directory per run. Keep image paths, receipts and episode outputs private.

The report decoder consumes external retinal embeddings in view order, with explicit role tokens. The frozen encoders produce 196 patches per 224 × 224 view. Independent CFP and OCTA projectors map them to the decoder width. The native vision pathway is used by the separate visual controller. Supply quality-controlled, preprocessed images. The loader resizes and normalizes them. Pairing, artifact correction and the participant split happen upstream.

The default report path uses one GPU in BF16. Select physical devices with `--report-gpus 0 --tool-gpu 1`. The tools can share the report GPU if memory permits. With bitsandbytes installed, `--nf4` enables a reduced-memory test or training run. Record this setting with the checkpoint.

## Local checks

The first command runs an update on synthetic images using local base and retinal weights. It saves and reloads temporary parameters, checks the frozen reference and exercises short generation calls. It does not require the study adapter. The two specialist checks are optional.

```bash
python -m pip install -e '.[model,agent,graph]'
python tests/gpu_check.py --base "$BASE" --cfp "$CFP" --octa "$OCTA" --nf4
python tests/check_retsam.py "$RETSAM_RUNTIME"
PYTHONPATH="$OCTA_GRAPH_ROOT:$PYTHONPATH" python tests/check_graph.py
```

These checks cover execution, not disease discrimination or clinical report quality.

## Training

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

## Specialists and provenance

The registry maps `tools` keys such as `CFP:optic_disc`, `CFP:retinal_vessels`, `OCTA:retinal_vessels` and `OCTA:faz` to entries with a `profile` and a `source_qc` mapping. Each image SHA-256 maps to `eligible`, `receipt` and `receipt_sha256`. The receipt contains a `reviews` array binding each approved target to its source. See [the tested example](tests/test_registry.py).

- RetSAM profiles `cfp_crop_recheck` and `cfp_disc_crop_recheck` require the verified runtime and target controller. Original checkpoint-based profiles also require `actor`, `policy_checkpoint`, `promotion_receipt` and matching deployment metadata. See [the loader](retina2cardio/tools.py).
- For an externally generated SAM-OCTA vessel prediction, use `octa_vessel_export`. Supply a same-grid binary prediction and model identifier in the signed-off review. For `octa_graph_faz`, expose the upstream `faz_segmentation` module on PYTHONPATH. This path consumes a verified prediction and does not train or invoke SAM-OCTA. The older `octa_native_sam2` and `octa_faz_native_sam2` controllers are separate alternatives.
- Only SCP and DCP permit FAZ requests. When available, bind a valid field using `valid_field_path` and `valid_field_sha256`. Only a verified full scan with `full_scan_verified` and `scan_mm` (width, height) enables an auxiliary FAZ area in mm². Pixel metrics and the mask history remain available. A successful execution alone cannot establish anatomical accuracy.

## Held-out evaluation

Use one row per participant, with columns `participant_id,label,screening_probability`. Keep labels outside inference and fix the decision threshold in advance. For example, if the prespecified threshold was 0.5, run `python -m retina2cardio.evaluate predictions.csv --threshold 0.5`. The command returns the confusion matrix and seven metrics without intermediate rounding. It does not resample patients or estimate confidence intervals.
