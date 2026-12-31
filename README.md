# Retina2Cardio-VLM

Qwen3-VL uses color fundus photography (CFP) and OCT angiography (OCTA) for coronary artery disease screening. It can [call retinal tools and generate a report](METHODS.md#native-inference).

## Quick check

Use Python 3.10+ with PyTorch. These offline tests use synthetic inputs.

```bash
python -m pip install -e '.[model,agent]'
python -m unittest discover -s tests -v
```

## Train and evaluate

See [METHODS.md](METHODS.md) for study configuration, weights and GPU checks.

```bash
python -m retina2cardio.workflow study.json
python -m retina2cardio.verify runs/study
```

## Run one case

Use matched views of one eye and set the model and registry paths as described in [Local models](METHODS.md#local-models).

```bash
python -m retina2cardio.request --root images --output request.json \
  --cfp cfp.png --dcp dcp.png --scp scp.png --rpcp rpcp.png

python -m retina2cardio --request request.json --image-root images \
  --base "$BASE" --cfp "$CFP" --octa "$OCTA" --checkpoint "$ADAPTER" \
  --registry "$REGISTRY" --output run
```

See `run/episode.json` for the report, tool calls and screening probability.

Patient data, trained study adapters and third-party weights are not included. Research use only.
