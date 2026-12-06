# OpenSight — Zero-Shot Object Detection

A clean rebuild of the original project as an open-vocabulary object detection application. It uses pretrained Grounding DINO weights for visual-language grounding; the Flask API, UI, input validation, post-processing, visualization, and tests are independently implemented in this repository.

## Why this rebuild

The earlier implementation used randomly initialized networks, synthetic examples, heuristic region proposals, and uncalibrated similarity scores. Those choices do not provide a reliable zero-shot detector. This version uses a model pretrained for phrase grounding rather than presenting a randomly initialized network as a working zero-shot model.

## Features

- Upload an image and query up to 30 object descriptions.
- Grounding DINO open-vocabulary phrase grounding.
- Configurable box and text thresholds.
- Coordinate clipping, degenerate-box filtering, class-aware NMS, and maximum detection count.
- Annotated image output and per-detection scores.
- Health endpoint and Docker deployment configuration.
- Unit tests for geometry and query normalization.

## Run locally

Python 3.11 is recommended. A GPU with sufficient VRAM is recommended; CPU inference is supported but may be slow.

    python -m venv .venv
    # Windows: .venv\Scripts\activate
    # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000. The first request downloads the model from Hugging Face and may take several minutes.

## API

POST /api/detect as multipart form data:
- image: image file
- queries: comma-separated phrases, e.g. red car, person, traffic light
- box_threshold: optional float from 0.05 to 0.95
- text_threshold: optional float from 0.05 to 0.95

GET /health returns service and model-loading status.

## Thresholds and false positives

The default thresholds are conservative starting points, not a universal calibration. Raising thresholds generally reduces weak predictions but may reduce recall. A detector can still produce false positives on blank or unrelated images. Do not interpret its score as a calibrated probability. Evaluate the chosen checkpoint and thresholds on a held-out negative-image set from the intended domain before deployment.

## Evaluation plan

Use a fixed, versioned test set with image-level train/validation/test separation. Include negative images (blank walls, empty floors, sky, textures), positive images (single and multiple instances, occlusion, small objects, clutter, varied lighting), unseen categories, and prompt variants. Report COCO mAP@[.50:.95], AP50, precision, recall, F1, false positives per image, and negative-image false-positive rate. Select thresholds on validation data only; report final metrics once on the held-out test set. No accuracy claim is made until these measurements are run on real labeled data.

## Deployment

The Dockerfile and render.yaml provide a starting point for Render. Model downloads require outbound network access and enough RAM/disk. Monitor memory and cold-start time. For production GPU inference, deploy the model service to a GPU-capable host and keep the Flask interface/API independently deployable.

## Model and licensing

The detector uses IDEA-Research/grounding-dino-tiny through Hugging Face Transformers. Review the model card, upstream license, and checkpoint terms before redistribution or commercial use. This repository does not bundle model weights.

## Disclaimer

Research prototype, not a safety-critical perception system. Validate outputs on your own data before relying on them.
