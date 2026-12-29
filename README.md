# Flower Classifier

Classifies photos of daisies, dandelions, roses, sunflowers and tulips. The model is kept simple:
the focus is the MLOps workflow around it.

Made by Maksym Tkach as an individual project for Data & AI 6.

**Status:** data preparation is reproducible. Training (Hydra, MLflow) and serving (FastAPI, Docker)
are in progress.

## Setup

You need [Git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/), which also installs the
right Python version.

```bash
git clone https://github.com/maksymtkach/flower-classifier-web.git
cd flower-classifier-web
uv sync
```

## Data

Get the original photos, either from DagsHub or from their public source:

```bash
uv run dvc pull data/flower_photos.dvc   # from DagsHub
uv run python -m src.download_data       # or from the public source
```

Then build the processed dataset:

```bash
uv run dvc repro
```

| Stage | What it does | Output |
|---|---|---|
| `split` | Drops exact duplicates, then assigns each photo to train, val or test | `data/splits.csv` (in Git) |
| `augment` | Resizes all photos and adds rotated and cropped copies of training photos | `data/processed` (in DVC) |

Photos are split **before** augmentation, so copies of a training photo never reach the validation
or test set. Settings are in `conf/data/flowers.yaml`, and DVC reruns only the stages they affect.

### DagsHub login

Pushing data needs a DagsHub access token. `--local` keeps the login out of Git.

```bash
uv run dvc remote modify --local remote auth basic
uv run dvc remote modify --local remote user <dagshub-username>
uv run dvc remote modify --local remote ask_password true
uv run dvc push
```

## Tests

```bash
uv run pytest
uv run ruff check src tests
```
