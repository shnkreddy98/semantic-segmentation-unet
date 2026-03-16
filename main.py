import argparse
import yaml

from src.train import train

def load_params(path: str = "params.yaml"):
    # Hyperparameters
    with open(path, 'r') as f:
        params = yaml.safe_load(f)
    return params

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

    train(args.save_every, args.total_epochs, args.batch_size, hyper_params, args.snapshot_path)