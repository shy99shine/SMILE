import os
import copy
import argparse
import random
from pathlib import Path
from easydict import EasyDict as edict
import gc

import numpy as np
import cv2

import torch
import torch.distributed as dist
from torch.multiprocessing import Process
from torch.utils.data import DataLoader, Subset
from torch_ema import ExponentialMovingAverage
import torchvision.utils as tu

from logger import Logger
import distributed_util as dist_util
from i2sb import Runner, download_ckpt
from corruption import build_corruption
from dataset import imagenet
from i2sb import ckpt_util

# added
from torch.utils.data import Dataset
from torchvision import transforms as T
from PIL import Image
from natsort import natsorted

Image.MAX_IMAGE_PIXELS = None

RESULT_DIR = Path("results")  # I2SB/results


def set_seed(seed):
    # https://github.com/pytorch/pytorch/issues/7068
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.


def clear_memory():
    """Clear GPU and system memory"""
    torch.cuda.empty_cache()
    gc.collect()


def get_image_files(folder_path, extensions=('.png', '.jpg', '.jpeg', '.tiff', '.tif')):
    """Get all image files from folder"""
    folder = Path(folder_path)
    image_files = []
    for ext in extensions:
        image_files.extend(folder.glob(f'*{ext}'))
        image_files.extend(folder.glob(f'*{ext.upper()}'))
    return natsorted(image_files)


def custom_transform(t):
    # convert to tensor
    tensor = T.ToTensor()(t)
    # scale to [-1, 1]
    scaled_tensor = (tensor * 2) - 1
    return scaled_tensor


def process_single_tile(image_path, output_path, runner, ckpt_opt, opt, log):
    """Process a single 256x256 tile image"""

    # Load image
    log.info(f"Loading tile: {image_path}")
    image = Image.open(image_path)

    # Verify size
    if image.size != (256, 256):
        log.warning(f"Image {image_path.name} is not 256x256 (actual: {image.size}), resizing...")
        image = image.resize((256, 256), Image.LANCZOS)

    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Transform
    transform = T.Compose([custom_transform])
    tile_tensor = transform(image).unsqueeze(0).to(opt.device)  # Add batch dimension

    # Process through model
    log.info(f"Processing tile through model...")
    xs, _ = runner.ddpm_sampling(
        ckpt_opt, tile_tensor, mask=None, cond=None,
        clip_denoise=opt.clip_denoise, nfe=opt.nfe, verbose=False
    )

    # Get processed tile
    processed_tile = xs[0, 0, ...]  # Remove batch dimension, keep first sample

    # Convert to numpy and save
    if torch.is_tensor(processed_tile):
        processed_tile = processed_tile.cpu().numpy()
        # Convert from [-1, 1] to [0, 1]
        processed_tile = (processed_tile + 1) / 2
        # Rearrange from CHW to HWC if needed
        if processed_tile.shape[0] == 3:
            processed_tile = np.transpose(processed_tile, (1, 2, 0))

    # Convert to uint8 and save
    processed_tile = np.clip(processed_tile * 255, 0, 255).astype(np.uint8)
    output_image = Image.fromarray(processed_tile)
    output_image.save(output_path)

    log.info(f"Saved processed tile to {output_path}")

    # Clean up memory
    del tile_tensor, processed_tile, image
    clear_memory()


def process_batch_of_tiles(image_paths, output_paths, runner, ckpt_opt, opt, log):
    """Process a batch of 256x256 tiles together for efficiency"""

    batch_size = len(image_paths)
    log.info(f"Processing batch of {batch_size} tiles...")

    # Load and transform all images in batch
    transform = T.Compose([custom_transform])
    batch_tensors = []

    for image_path in image_paths:
        image = Image.open(image_path)

        # Verify/resize
        if image.size != (256, 256):
            image = image.resize((256, 256), Image.LANCZOS)

        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')

        tile_tensor = transform(image)
        batch_tensors.append(tile_tensor)

    # Stack into batch
    batch_tensor = torch.stack(batch_tensors).to(opt.device)

    # Process through model
    xs, _ = runner.ddpm_sampling(
        ckpt_opt, batch_tensor, mask=None, cond=None,
        clip_denoise=opt.clip_denoise, nfe=opt.nfe, verbose=False
    )

    # Save each processed tile
    for idx, output_path in enumerate(output_paths):
        processed_tile = xs[0, idx, ...]  # Get idx-th tile from batch

        # Convert to numpy
        if torch.is_tensor(processed_tile):
            processed_tile = processed_tile.cpu().numpy()
            # Convert from [-1, 1] to [0, 1]
            processed_tile = (processed_tile + 1) / 2
            # Rearrange from CHW to HWC
            if processed_tile.shape[0] == 3:
                processed_tile = np.transpose(processed_tile, (1, 2, 0))

        # Convert to uint8 and save
        processed_tile = np.clip(processed_tile * 255, 0, 255).astype(np.uint8)
        output_image = Image.fromarray(processed_tile)
        output_image.save(output_path)

    log.info(f"Saved {batch_size} processed tiles")

    # Clean up memory
    del batch_tensor, batch_tensors
    clear_memory()


@torch.no_grad()
def main(opt):
    log = Logger(0, ".log")

    # get (default) ckpt option
    ckpt_opt = ckpt_util.build_ckpt_option(opt, log, RESULT_DIR / opt.ckpt)
    nfe = opt.nfe or ckpt_opt.interval - 1
    opt.nfe = nfe  # Store nfe in opt for later use

    # build runner (load model once)
    log.info("Loading model...")
    runner = Runner(ckpt_opt, log, save_opt=False)

    # handle use_fp16 for ema
    if opt.use_fp16:
        runner.ema.copy_to()
        runner.net.diffusion_model.convert_to_fp16()
        runner.ema = ExponentialMovingAverage(runner.net.parameters(), decay=0.99)

    # Check if processing single image or folder
    if opt.image_path and opt.output_path:
        # Single tile processing
        log.info("Processing single tile...")
        process_single_tile(
            opt.image_path,
            opt.output_path,
            runner,
            ckpt_opt,
            opt,
            log
        )

    elif opt.input_folder and opt.output_folder:
        # Folder processing
        log.info("Processing folder of tiles...")

        # Get all image files
        image_files = get_image_files(opt.input_folder)
        log.info(f"Found {len(image_files)} tiles to process")

        # Create output folder
        output_folder = Path(opt.output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

        # Process in batches for efficiency
        batch_size = opt.batch_size
        num_images = len(image_files)
        num_batches = (num_images + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, num_images)

            batch_image_paths = image_files[start_idx:end_idx]
            batch_output_paths = [
                output_folder / f"processed_{img_path.name}"
                for img_path in batch_image_paths
            ]

            # Filter out already processed images if not overwriting
            if not opt.overwrite:
                filtered_image_paths = []
                filtered_output_paths = []
                for img_path, out_path in zip(batch_image_paths, batch_output_paths):
                    if not out_path.exists():
                        filtered_image_paths.append(img_path)
                        filtered_output_paths.append(out_path)
                    else:
                        log.info(f"Skipping {img_path.name} (already processed)")

                batch_image_paths = filtered_image_paths
                batch_output_paths = filtered_output_paths

            if len(batch_image_paths) == 0:
                continue

            log.info(f"\n=== Processing batch {batch_idx + 1}/{num_batches} ({len(batch_image_paths)} tiles) ===")

            try:
                # Process batch
                process_batch_of_tiles(
                    batch_image_paths,
                    batch_output_paths,
                    runner,
                    ckpt_opt,
                    opt,
                    log
                )
            except Exception as e:
                log.error(f"Error processing batch {batch_idx + 1}: {str(e)}")
                # Try processing individually if batch fails
                log.info("Attempting to process tiles individually...")
                for img_path, out_path in zip(batch_image_paths, batch_output_paths):
                    try:
                        process_single_tile(img_path, out_path, runner, ckpt_opt, opt, log)
                    except Exception as e2:
                        log.error(f"Error processing {img_path.name}: {str(e2)}")
                        continue

            # Clear memory between batches
            clear_memory()

            log.info(f"Completed {min(end_idx, num_images)}/{num_images} tiles")

        log.info("All tiles processed!")

    else:
        log.error(
            "Please provide either single image arguments (--image-path, --output-path) or folder arguments (--input-folder, --output-folder)")
        return

    del runner


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)

    # Single tile arguments
    parser.add_argument("--image-path", type=str, help="path to single 256x256 tile image")
    parser.add_argument("--output-path", type=str, help="path to save processed tile")

    # Folder processing arguments
    parser.add_argument("--input-folder", type=str, help="folder containing 256x256 tile images")
    parser.add_argument("--output-folder", type=str, help="folder to save processed tiles")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing output files")

    # sample
    parser.add_argument("--batch-size", type=int, default=4, help="number of tiles to process simultaneously")
    parser.add_argument("--ckpt", type=str, required=True, help="the checkpoint name from which we wish to sample")
    parser.add_argument("--nfe", type=int, default=None, help="sampling steps")
    parser.add_argument("--clip-denoise", action="store_true", help="clamp predicted image to [-1,1] at each")
    parser.add_argument("--use-fp16", action="store_true", help="use fp16 network weight for faster sampling")

    # added for conditional sampling
    parser.add_argument("--corrupt", type=str, default="mixture", help="restoration task")
    parser.add_argument("--cond-x1", action="store_true", help="conditional the network on degraded images")

    arg = parser.parse_args()

    opt = edict(
        device="cuda",
        global_rank=0,
        local_rank=0,
        global_size=1,
    )
    opt.update(vars(arg))

    # one-time download: ADM checkpoint
    download_ckpt("data/")

    set_seed(opt.seed)

    # Single GPU setup
    torch.cuda.set_device(0)
    main(opt)