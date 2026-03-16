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

---

## Local Setup

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

### 2. Clone and install dependencies

```bash
git clone <your-repo-url>
cd semantic-segmentation
uv sync
```

### 3. Download COCO data

```bash
bash download_coco.sh
```

Downloads train images (~18GB) and annotations (~241MB) to `data/`:
```
data/
  train2017/
  annotations/
```

### 4. Train locally

Edit `params.yaml` to adjust hyperparameters before running:

```yaml
LEARNING_RATE: 0.0001
IMAGE_HEIGHT: 160
IMAGE_WIDTH: 240
NUM_CLASSES: 91
DATA_DIR: data
```

Single node, all available GPUs:
```bash
torchrun --nproc_per_node=gpu main.py <total_epochs> <save_every> --batch_size 4
```

Resume from a previous snapshot:
```bash
torchrun --nproc_per_node=gpu main.py <total_epochs> <save_every> --snapshot_path snapshot.pt
```

---

## AWS Multi-node Setup (ParallelCluster + Slurm)

This runs distributed training across multiple GPU instances on AWS. You need a management EC2 instance (any size, even t2.micro) to set up the cluster from.

### 0. Provision the management instance with Terraform (optional)

Instead of manually launching an EC2 instance from the console, you can use the included Terraform config to provision it automatically.

**Prerequisites:** AWS CLI configured and Terraform installed.

```bash
aws configure
# Enter: Access Key ID, Secret Access Key, region: us-east-1, output: json
```

```bash
cd terraform
terraform init
terraform apply
```

This creates a `t2.micro` Ubuntu 22.04 instance with an IAM role (`AdministratorAccess` + SSM) and no inbound ports. Connect via SSM — no SSH key needed:

Install the Session Manager plugin (required for SSM sessions):

```bash
curl "https://s3.amazonaws.com/session-manager-downloads/plugin/latest/ubuntu_64bit/session-manager-plugin.deb" -o "/tmp/session-manager-plugin.deb"
sudo dpkg -i /tmp/session-manager-plugin.deb
```

Then connect:

```bash
aws ssm start-session --target <instance_id> --region us-east-1
# instance_id is printed in terraform output
```

> **Tear down:** Run `terraform destroy` when done to avoid ongoing charges.

---

### 1. On your management EC2 instance, install pcluster

```bash
python3 -m pip install --upgrade pip
python3 -m pip install --user --upgrade virtualenv
python3 -m virtualenv ~/apc-ve
source ~/apc-ve/bin/activate
python3 -m pip install --upgrade "aws-parallelcluster"

# install Node.js (required by pcluster)
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.38.0/install.sh | bash
chmod ug+x ~/.nvm/nvm.sh
source ~/.nvm/nvm.sh
nvm install --lts

# verify
pcluster version
```

> Each new session you'll need to reactivate the venv: `source ~/apc-ve/bin/activate`

### 2. Attach an IAM role to the management instance

> **Skip this step if you used Terraform** — the IAM role is already attached.

Go to **AWS Console → EC2 → Your instance → Actions → Security → Modify IAM role** and attach a role with `AdministratorAccess`. This lets pcluster talk to AWS APIs without credentials.

### 3. Configure AWS region

```bash
aws configure
# leave keys blank, just set region and output format
# Default region: us-east-1
# Default output: json
```

### 4. Create a key pair

Go to **AWS Console → EC2 → Key Pairs** (region: us-east-1) → Create key pair → type **ED25519**. Download the `.pem` to your local machine.

### 5. Configure the cluster

Update `config.yaml` with your subnet and key name:

```yaml
Region: us-east-1

Image:
  Os: ubuntu2204

SharedStorage:
  - MountDir: /shared
    Name: shared-fs
    StorageType: FsxLustre
    FsxLustreSettings:
      StorageCapacity: 1200
      DeploymentType: SCRATCH_1
      StorageType: SSD

HeadNode:
  InstanceType: c5.xlarge
  Networking:
    SubnetId: <your-subnet-id>
  Ssh:
    KeyName: <your-key-name>

Scheduling:
  Scheduler: slurm
  SlurmQueues:
  - Name: train
    ComputeResources:
    - Name: g4dnxlarge
      InstanceType: g4dn.xlarge
      MinCount: 0
      MaxCount: 5
    Networking:
      SubnetIds:
      - <your-subnet-id>
```

> **Note:** `g4dn.xlarge` has 1 T4 GPU (16GB VRAM) per node. Make sure you have a vCPU quota for G instances — request an increase via **AWS Console → Service Quotas → EC2 → Running On-Demand G and VT instances** (need at least 20 vCPUs for 5 nodes).

### 6. Create the cluster

```bash
pcluster create-cluster --cluster-name dist-ml --cluster-configuration config.yaml --region us-east-1
```

Track progress:
```bash
pcluster list-clusters --region us-east-1
```

Wait until `clusterStatus` shows `CREATE_COMPLETE`.

### 7. SSH into the head node

```bash
pcluster ssh --cluster-name dist-ml -i ~/path/to/your-key.pem --region us-east-1
```

### 8. On the head node, install uv and clone the repo

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
cd /shared
git clone <your-repo-url>
cd semantic-segmentation
uv sync
```

### 9. Download COCO to shared storage

Update `DATA_DIR` in `params.yaml` to `/shared/data`, then:

```bash
bash download_coco.sh
```

All compute nodes share `/shared` via FSx Lustre so the data only needs to be downloaded once.

### 10. Submit the training job

Update `sbatch_run.sh` with your node count if needed, then:

```bash
sbatch sbatch_run.sh
```

Monitor the job:
```bash
squeue                  # job status
tail -f slurm-<id>.out  # live logs
```

Snapshots are saved to `snapshot.pt` every `save_every` epochs from rank 0. If the job is interrupted, resubmitting will automatically resume from the latest snapshot.

### 11. Delete the cluster when done

```bash
pcluster delete-cluster --cluster-name dist-ml --region us-east-1
```

This terminates all compute nodes and deletes the FSx filesystem. Don't forget this step — FSx bills continuously until deleted.

---

## Dataset

[COCO 2017](https://cocodataset.org) — 118k training images, 91 object categories. Annotations are converted from polygons to pixel masks using `pycocotools`. Each pixel is labeled with its category ID (0 = background).
