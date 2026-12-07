# SMILE: Schrödinger bridge for Multiplex ImmunoLabel Estimation 

Diffusion-based model for virtually converting H&E to multiplex IHC histological images

## About
SMILE workflow includes training the [Image-to-Image Schrödinger Bridge](https://github.com/NVlabs/I2SB), which is implemented using the official PyTorch codebase. The network architecture employs the Ablated Diffusion Model (ADM) U-Net.

In inference, SMILE generates virtual mIHC images through an iterative sampling process that begins directly from the source H&E image rather than from Gaussian noise.


## Installation
Linux conda environment installation command:
```bash
conda env create -f smile2.yml 
conda activate smile2
```

## Training commands
- `--num-itr`= (total # of training pair / 128) * 100 + 1
- `--lr-step` = total # of training pair / 128
- `--save-pt-every` = (total # of training pair / 128) * 10
- `--val-every` = (total # of training pair / 128) * 10
- `--dataset-dir`: path for the training/val sets
  
### Dataset structure
`--dataset-dir` must contain paired, co-registered H&E and mIHC tiles:

    dataset-dir/
    ├── train/
    │   ├── HE/
    │   └── IHC/
    └── val/
        ├── HE/
        └── IHC/
- Tiles: RGB `.png`, 256 × 256 px, at 10x (≈ X µm/px). Other formats are ignored.
- H&E and IHC tiles are paired by natural-sorted filename order, so give each pair
  the same filename (e.g. `tile_0001.png` in both `HE/` and `IHC/`) and keep the
  number of files in both folders identical.
  
```bash
python train.py --name "HE2IHC" --num-itr 36501 --lr-step 365 --corrupt "mixture" --save-pt-every 3650 --val-every 3650 --image-size 256 --dataset-dir /home/labuser1/Desktop/tiles_10x_2026 --batch-size 128 --microbatch 1 --beta-max 0.3 --log-dir /home/labuser1/PycharmProjects/i2sb_uncon/logs 
```

## Inference commands (WSIs with tissue mask)
Inference input requirement: 
- `--ckpt`: model name
- `--input-folder`: H&E WSI path
- `--mask-folder`: H&E WSI tissue mask path
- `--output-folder`: desired output path

```bash
python sample4.py --nfe 32 --corrupt "mixture" --ckpt "HE2IHC" --batch-size 1 --use-fp16 --input-folder /home/labuser1/Desktop/external_scan_paper/pc2 --mask-folder /home/labuser1/Desktop/external_scan_paper/pc2/TA --output-folder /home/labuser1/Desktop/external_scan_paper/pc2/inferredihc
```

## Inference commands (tiles without tissue mask)
Inference input requirement: 
- `--ckpt`: model name
- `--input-folder`: H&E tile path
- `--output-folder`: desired output path

```bash
python sample_tiles.py --nfe 32 --corrupt "mixture" --ckpt "HE2IHC" --batch-size 1 --use-fp16 --input-folder /home/labuser1/Desktop/external_scan_paper/pc2 --output-folder /home/labuser1/Desktop/external_scan_paper/pc2/inferredihc
```

Portions of this code are adapted from I2SB (NVIDIA) and are licensed under the NVIDIA Source Code License (see LICENSE). This license permits non-commercial use only.
