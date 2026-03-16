# Semantic Segmentation on COCO

UNet trained on COCO 2017 for multi-class semantic segmentation, distributed across multiple GPUs using PyTorch DDP and `torchrun`.

## Architecture

Standard UNet with double conv blocks, batch norm, and skip connections. Output is a per-pixel class map over 91 COCO categories (0 = background).

```
Input (3, H, W)
  → Encoder: [64, 128, 256, 512]
  → Bottleneck: 1024
  → Decoder: [512, 256, 128, 64]
  → Output (91, H, W)
```

## Setup

```bash
uv sync
```

Download COCO train data:
```bash
bash download_coco.sh
```

This downloads to `data/` with the expected structure:
```
data/
  train2017/
  annotations/
```

## Training

Edit `params.yaml` to set hyperparameters:

```yaml
LEARNING_RATE: 0.0001
IMAGE_HEIGHT: 160
IMAGE_WIDTH: 240
BATCH_SIZE: 4
NUM_CLASSES: 91
DATA_DIR: data
```

Single node, all GPUs:
```bash
torchrun --nproc_per_node=gpu main.py <total_epochs> <save_every> --batch_size 4
```

Resume from snapshot:
```bash
torchrun --nproc_per_node=gpu main.py <total_epochs> <save_every> --snapshot_path snapshot.pt
```

## Multi-node (Slurm / AWS ParallelCluster)

Update `sbatch_run.sh` with your node count and submit:
```bash
sbatch sbatch_run.sh
```

Snapshots are saved to `snapshot.pt` every `save_every` epochs from rank 0. Training automatically resumes from the latest snapshot if one exists.

## Dataset

[COCO 2017](https://cocodataset.org) — 118k training images, 91 object categories. Annotations are converted from polygons to pixel masks using `pycocotools`. Each pixel is labeled with its category ID (0 = background).
