# Retina2Cardio-VLM

Research code for coronary artery disease screening from color fundus photography (CFP) and OCT angiography (OCTA). Qwen3-VL drafts a report, requests retinal measurements and revises its findings using the returned evidence.

## Quick check

Use Python 3.10+ with PyTorch. These offline tests use synthetic inputs.

```bash
python -m pip install -e '.[model,agent]'
python -m unittest discover -s tests -v
```

## Train and evaluate

Use a private study configuration with reviewed teachers, masks and fixed participant splits. [Configuration and GPU checks](METHODS.md) cover the required inputs.

```bash
python -m retina2cardio.workflow study.json
python -m retina2cardio.verify runs/study
```

## Run one case

Use matched views of one eye. Set the paths below to local weights, a trained report adapter with retinal projectors and a specialist registry.

```bash
python -m retina2cardio.request --root images --output request.json \
  --cfp cfp.png --dcp dcp.png --scp scp.png --rpcp rpcp.png

python -m retina2cardio --request request.json --image-root images \
  --base "$BASE" --cfp "$CFP" --octa "$OCTA" --checkpoint "$ADAPTER" \
  --registry "$REGISTRY" --output run
```

Inspect `run/episode.json` for the draft, tool requests, evidence and final screening probability. Use `--no-tools` in place of `--registry` for the ablation.

Patient data, trained study adapters and third-party weights are not included. Research use only.
