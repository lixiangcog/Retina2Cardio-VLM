# Retina2Cardio-VLM

## Abstract

Retina2Cardio-VLM combines color fundus photography (CFP) and optical coherence tomography angiography (OCTA) to support coronary artery disease screening. It aligns OCTA features from each retinal layer with vascular biomarkers through contrastive learning and integrates them with retinal morphology from CFP. To check its preliminary findings, the model calls segmentation tools and revises the report using measurements that clinicians can trace to the source images and masks.

## Installation

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[model,agent]'
```

## Training

```bash
python -m retina2cardio train --data data --weights weights --output runs/model
```

## Testing

```bash
python -m retina2cardio test --run runs/model
```
