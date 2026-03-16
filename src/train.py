import albumentations as A
import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from tqdm import tqdm

from src.model import UNET
from src.dataset import COCODataset


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        probs = torch.softmax(predictions, dim=1)
        targets_one_hot = torch.zeros_like(probs)
        targets_one_hot.scatter_(1, targets.unsqueeze(1), 1)
        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


def ddp_setup():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    init_process_group(backend="nccl")


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_data: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        save_every: int,
        snapshot_path: str,
    ) -> None:
        self.gpu_id = int(os.environ["LOCAL_RANK"])
        self.model = model.to(self.gpu_id)
        self.train_data = train_data
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.save_every = save_every
        self.epochs_run = 0
        self.snapshot_path = snapshot_path
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()
        self.scaler = torch.amp.GradScaler()

        if os.path.exists(snapshot_path):
            print("Loading snapshot")
            self._load_snapshot(snapshot_path)

        self.model = DDP(self.model, device_ids=[self.gpu_id])

    def _load_snapshot(self, snapshot_path):
        loc = f"cuda:{self.gpu_id}"
        snapshot = torch.load(snapshot_path, map_location=loc)
        self.model.load_state_dict(snapshot["MODEL_STATE"])
        self.epochs_run = snapshot["EPOCHS_RUN"]
        print(f"Resuming training from snapshot at Epoch {self.epochs_run}")

    def _run_batch(self, source, targets):
        self.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            outputs = self.model(source)
            loss = self.ce_loss(outputs, targets) + self.dice_loss(outputs, targets)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

    def _run_epoch(self, epoch: int):
        b_sz = len(next(iter(self.train_data))[0])
        print(f"[GPU{self.gpu_id}] Epoch {epoch} | Batchsize: {b_sz} | Steps: {len(self.train_data)}")
        self.train_data.sampler.set_epoch(epoch)
        loop = tqdm(self.train_data, disable=self.gpu_id != 0)
        for source, targets in loop:
            source = source.to(self.gpu_id)
            targets = targets.long().to(self.gpu_id)
            self._run_batch(source, targets)

    def _save_snapshot(self, epoch: int):
        snapshot = {
            "MODEL_STATE": self.model.module.state_dict(),
            "EPOCHS_RUN": epoch,
        }
        torch.save(snapshot, self.snapshot_path)
        print(f"Epoch {epoch} | Training snapshot saved at {self.snapshot_path}")

    def train(self, max_epochs: int):
        for epoch in range(self.epochs_run, max_epochs):
            self._run_epoch(epoch)
            self.scheduler.step()
            if self.gpu_id == 0 and epoch % self.save_every == 0:
                self._save_snapshot(epoch)

def load_params(path: str = "params.yaml"):
    # Hyperparameters
    with open(path, 'r') as f:
        params = yaml.safe_load(f)
    return params

def load_train_objs(hyper_params: dict) -> tuple:
    train_transform = A.Compose(
        [
            A.Resize(height=hyper_params['IMAGE_HEIGHT'], width=hyper_params['IMAGE_WIDTH']),
            A.Rotate(limit=35, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )
    trainset = COCODataset(hyper_params['DATA_DIR'], "train2017", transform=train_transform)
    model = UNET(in_channels=3, out_channels=hyper_params['NUM_CLASSES'])
    optimizer = optim.Adam(model.parameters(), lr=hyper_params['LEARNING_RATE'])
    return trainset, model, optimizer


def make_scheduler(optimizer, total_epochs):
    return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)


def prepare_dataloader(dataset: Dataset, batch_size: int, hyper_params: dict) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=hyper_params['PIN_MEMORY'],
        shuffle=False,
        sampler=DistributedSampler(dataset),
        num_workers=hyper_params['NUM_WORKERS'],
    )


def train(save_every: int, total_epochs: int, batch_size: int, hyper_params: dict, snapshot_path: str = "snapshot.pt"):
    ddp_setup()
    trainset, model, optimizer = load_train_objs(hyper_params)
    scheduler = make_scheduler(optimizer, total_epochs)
    train_data = prepare_dataloader(trainset, batch_size, hyper_params)
    trainer = Trainer(model, train_data, optimizer, scheduler, save_every, snapshot_path)
    trainer.train(total_epochs)
    destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="COCO semantic segmentation training")
    parser.add_argument("total_epochs", type=int, help="Total epochs to train the model")
    parser.add_argument("save_every", type=int, help="How often to save a snapshot")
    parser.add_argument(
        "--batch_size",
        default=32,
        type=int,
        help="Input batch size on each device (default: 4)",
    )
    parser.add_argument(
        "--snapshot_path",
        default="snapshot.pt",
        type=str,
        help="Path to save/load training snapshots (default: snapshot.pt)",
    )
    args = parser.parse_args()
    hyper_params = load_params()

    train(args.save_every, args.total_epochs, args.batch_size, args.snapshot_path, hyper_params)
