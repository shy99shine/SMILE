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


def find_corresponding_mask(image_path, mask_folder):
    """Find corresponding mask for an image"""
    image_name = image_path.stem
    mask_folder = Path(mask_folder)

    # Try different mask naming conventions
    possible_names = [
        f"{image_name}.tif",
        f"{image_name}.png",
        f"{image_name}.jpg",
        f"{image_name}_mask.tif",
        f"{image_name}_mask.png",
        f"{image_name}_HE.tif",  # Based on your example
    ]

    for name in possible_names:
        mask_path = mask_folder / name
        if mask_path.exists():
            return mask_path

    return None


def tile_image(image, mask, tile_size=256, overlap=0):
    """
    Tile a large image into smaller patches

    Args:
        image: numpy array of shape (H, W, C)
        mask: numpy array of shape (H, W) with tissue mask
        tile_size: size of each tile
        overlap: overlap between tiles

    Returns:
        tiles: list of image tiles
        tile_coords: list of (row, col) coordinates for each tile
        valid_tiles: list of boolean indicating if tile should be processed
    """
    h, w = image.shape[:2]
    tiles = []
    tile_coords = []
    valid_tiles = []

    step = tile_size - overlap

    for row in range(0, h - tile_size + 1, step):
        for col in range(0, w - tile_size + 1, step):
            # Extract tile
            tile = image[row:row + tile_size, col:col + tile_size]
            mask_tile = mask[row:row + tile_size, col:col + tile_size]

            # Check tissue percentage
            tissue_percentage = np.sum(mask_tile) / (tile_size * tile_size)
            should_process = tissue_percentage >= 0.05  # 5% threshold

            tiles.append(tile)
            tile_coords.append((row, col))
            valid_tiles.append(should_process)

    # Handle edge cases - tiles that don't fit exactly
    # Right edge
    if w % step != 0:
        col = w - tile_size
        for row in range(0, h - tile_size + 1, step):
            tile = image[row:row + tile_size, col:col + tile_size]
            mask_tile = mask[row:row + tile_size, col:col + tile_size]
            tissue_percentage = np.sum(mask_tile) / (tile_size * tile_size)
            should_process = tissue_percentage >= 0.05

            tiles.append(tile)
            tile_coords.append((row, col))
            valid_tiles.append(should_process)

    # Bottom edge
    if h % step != 0:
        row = h - tile_size
        for col in range(0, w - tile_size + 1, step):
            tile = image[row:row + tile_size, col:col + tile_size]
            mask_tile = mask[row:row + tile_size, col:col + tile_size]
            tissue_percentage = np.sum(mask_tile) / (tile_size * tile_size)
            should_process = tissue_percentage >= 0.05

            tiles.append(tile)
            tile_coords.append((row, col))
            valid_tiles.append(should_process)

    # Bottom-right corner
    if h % step != 0 and w % step != 0:
        row = h - tile_size
        col = w - tile_size
        tile = image[row:row + tile_size, col:col + tile_size]
        mask_tile = mask[row:row + tile_size, col:col + tile_size]
        tissue_percentage = np.sum(mask_tile) / (tile_size * tile_size)
        should_process = tissue_percentage >= 0.05

        tiles.append(tile)
        tile_coords.append((row, col))
        valid_tiles.append(should_process)

    return tiles, tile_coords, valid_tiles


def stitch_tiles(tiles, tile_coords, original_shape, tile_size=256, overlap=0):
    """
    Stitch tiles back together into a large image

    Args:
        tiles: list of processed tiles
        tile_coords: list of (row, col) coordinates for each tile
        original_shape: (H, W, C) shape of original image
        tile_size: size of each tile
        overlap: overlap between tiles

    Returns:
        stitched_image: reconstructed large image
    """
    h, w, c = original_shape
    stitched = np.zeros((h, w, c), dtype=np.float32)
    weight_map = np.zeros((h, w), dtype=np.float32)

    for tile, (row, col) in zip(tiles, tile_coords):
        # Convert tile from tensor to numpy if needed
        if torch.is_tensor(tile):
            tile = tile.cpu().numpy()
            # Convert from [-1, 1] to [0, 1]
            tile = (tile + 1) / 2
            # Rearrange from CHW to HWC if needed
            if tile.shape[0] == 3:
                tile = np.transpose(tile, (1, 2, 0))

        # Add tile to stitched image
        end_row = min(row + tile_size, h)
        end_col = min(col + tile_size, w)

        tile_h = end_row - row
        tile_w = end_col - col

        stitched[row:end_row, col:end_col] += tile[:tile_h, :tile_w]
        weight_map[row:end_row, col:end_col] += 1

    # Normalize by weight map to handle overlaps
    weight_map[weight_map == 0] = 1  # Avoid division by zero
    stitched = stitched / weight_map[:, :, np.newaxis]

    return stitched


def custom_transform(t):
    # convert to tensor
    tensor = T.ToTensor()(t)
    # scale to [-1, 1]
    scaled_tensor = (tensor * 2) - 1
    return scaled_tensor


def process_single_image(image_path, mask_path, output_path, runner, ckpt_opt, opt, log):
    """Process a single image with proper memory management"""

    # Load large H&E image and mask
    log.info(f"Loading image: {image_path}")
    large_image = np.array(Image.open(image_path))

    log.info(f"Loading mask: {mask_path}")
    mask = np.array(Image.open(mask_path))

    # Convert mask to binary if needed
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]
    mask = (mask > 0).astype(np.float32)

    log.info(f"Image shape: {large_image.shape}, mask shape: {mask.shape}")

    # Tile the image
    log.info("Tiling image...")
    tiles, tile_coords, valid_tiles = tile_image(large_image, mask, tile_size=256, overlap=0)
    log.info(f"Created {len(tiles)} tiles, {sum(valid_tiles)} need processing")

    # Transform for preprocessing
    transform = T.Compose([custom_transform])

    processed_tiles = []

    # Process tiles in batches
    batch_size = opt.batch_size
    num_batches = (len(tiles) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(tiles))

        batch_tiles = []
        batch_should_process = []

        # Prepare batch
        for i in range(start_idx, end_idx):
            tile = tiles[i]
            should_process = valid_tiles[i]

            if should_process:
                # Convert to PIL and apply transform
                if isinstance(tile, np.ndarray):
                    tile_pil = Image.fromarray(tile.astype(np.uint8))
                else:
                    tile_pil = tile

                tile_tensor = transform(tile_pil)
                batch_tiles.append(tile_tensor)
                batch_should_process.append(True)
            else:
                # Keep original tile, just convert to tensor format for consistency
                if isinstance(tile, np.ndarray):
                    tile_pil = Image.fromarray(tile.astype(np.uint8))
                else:
                    tile_pil = tile
                tile_tensor = transform(tile_pil)
                batch_tiles.append(tile_tensor)
                batch_should_process.append(False)

        # Stack into batch tensor
        if batch_tiles:
            batch_tensor = torch.stack(batch_tiles).to(opt.device)

            # Process each tile in the batch
            for i, (tile_tensor, should_process) in enumerate(zip(batch_tensor, batch_should_process)):
                if should_process:
                    # Process through model
                    tile_input = tile_tensor.unsqueeze(0)  # Add batch dimension

                    xs, _ = runner.ddpm_sampling(
                        ckpt_opt, tile_input, mask=None, cond=None,
                        clip_denoise=opt.clip_denoise, nfe=opt.nfe, verbose=False
                    )
                    processed_tile = xs[0, 0, ...]  # Remove batch dimension, keep first sample
                    processed_tiles.append(processed_tile.cpu())
                else:
                    # Keep original tile
                    processed_tiles.append(tile_tensor.cpu())

            # Clear batch from GPU memory
            del batch_tensor
            clear_memory()

        # Progress update
        if (batch_idx + 1) % 5 == 0:
            log.info(f"Processed batch {batch_idx + 1}/{num_batches}")

    # Stitch tiles back together
    log.info("Stitching tiles back together...")
    stitched_image = stitch_tiles(processed_tiles, tile_coords, large_image.shape, tile_size=256, overlap=0)

    # Convert to uint8 and save
    stitched_image = np.clip(stitched_image * 255, 0, 255).astype(np.uint8)
    output_image = Image.fromarray(stitched_image)
    output_image.save(output_path)

    log.info(f"Saved processed image to {output_path}")

    # Clean up memory
    del large_image, mask, tiles, processed_tiles, stitched_image
    clear_memory()


@torch.no_grad()
def main(opt):
    log = Logger(0, ".log")

    # get (default) ckpt option
    ckpt_opt = ckpt_util.build_ckpt_option(opt, log, RESULT_DIR / opt.ckpt)
    nfe = opt.nfe or ckpt_opt.interval - 1

    # build runner (load model once)
    log.info("Loading model...")
    runner = Runner(ckpt_opt, log, save_opt=False)

    # handle use_fp16 for ema
    if opt.use_fp16:
        runner.ema.copy_to()
        runner.net.diffusion_model.convert_to_fp16()
        runner.ema = ExponentialMovingAverage(runner.net.parameters(), decay=0.99)

    # Check if processing single image or folder
    if opt.large_image_path and opt.mask_path and opt.output_path:
        # Single image processing (original functionality)
        log.info("Processing single image...")
        process_single_image(
            opt.large_image_path,
            opt.mask_path,
            opt.output_path,
            runner,
            ckpt_opt,
            opt,
            log
        )

    elif opt.input_folder and opt.output_folder:
        # Folder processing (new functionality)
        log.info("Processing folder of images...")

        # Get all image files
        image_files = get_image_files(opt.input_folder)
        log.info(f"Found {len(image_files)} images to process")

        # Create output folder
        output_folder = Path(opt.output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

        # Process each image
        for idx, image_path in enumerate(image_files, 1):
            log.info(f"\n=== Processing image {idx}/{len(image_files)}: {image_path.name} ===")

            # Find corresponding mask
            if opt.mask_folder:
                mask_path = find_corresponding_mask(image_path, opt.mask_folder)
            else:
                # Assume mask is in same folder with same name
                mask_path = image_path.parent / image_path.name

            # Check if mask exists
            if not mask_path or not mask_path.exists():
                log.warning(f"Mask not found for {image_path.name}, skipping")
                continue

            # Construct output path
            output_path = output_folder / f"processed_{image_path.name}"

            # Skip if already processed
            if output_path.exists() and not getattr(opt, 'overwrite', False):
                log.info(f"Output already exists: {output_path}, skipping")
                continue

            try:
                # Process single image
                process_single_image(image_path, mask_path, output_path, runner, ckpt_opt, opt, log)

            except Exception as e:
                log.error(f"Error processing {image_path}: {str(e)}")
                continue

            # Clear memory between images
            clear_memory()

            log.info(f"Completed {idx}/{len(image_files)} images")

        log.info("All images processed!")

    else:
        log.error(
            "Please provide either single image arguments (--large-image-path, --mask-path, --output-path) or folder arguments (--input-folder, --output-folder)")
        return

    del runner


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)

    # Original single image arguments
    parser.add_argument("--large-image-path", type=str, help="path to large H&E image")
    parser.add_argument("--mask-path", type=str, help="path to tissue mask")
    parser.add_argument("--output-path", type=str, help="path to save stitched output")
    parser.add_argument("--save-debug", action="store_true", help="save debug image showing processed areas")

    # New folder processing arguments
    parser.add_argument("--input-folder", type=str, help="folder containing input images")
    parser.add_argument("--mask-folder", type=str,
                        help="folder containing masks (if not provided, assumes masks are in input folder)")
    parser.add_argument("--output-folder", type=str, help="folder to save processed images")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing output files")

    # sample
    parser.add_argument("--batch-size", type=int, default=1)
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

