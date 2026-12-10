import argparse
import logging
import os
from pathlib import Path

import torch

from napari_dinosim.utils import SAM2Processor, get_nhwc_image, load_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
from glob import glob

import numpy as np
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(
        description="Generate SAM2 masks for images."
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to a single image or a directory of images.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sam2_masks",
        help="Directory to save the generated masks (default: sam2_masks).",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="tiny",
        help="SAM2 model type ('tiny', 'small', 'base', 'large') (default: 'tiny').",
    )
    parser.add_argument(
        "--points_per_side",
        type=int,
        default=16,
        help="Points per side for SAM2 model (default: 16).",
    )
    parser.add_argument(
        "--cuda_device",
        type=str,
        default="0",
        help="CUDA device to use (e.g., '0', '1', or 'cpu') (default: '0').",
    )

    args = parser.parse_args()

    if args.cuda_device == "cpu":
        device = torch.device("cpu")
    else:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device
        device = (
            torch.device("cuda:0")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

    logger.info(f"Using device: {device}")

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = []
    if input_path.is_file():
        image_files.append(input_path)
    elif input_path.is_dir():
        logger.info(f"Searching for images in {input_path}...")
        image_files.extend(
            [
                Path(img_path)
                for img_path in glob(os.path.join(str(input_path), "*.*"))
            ]
        )
    else:
        logger.error(
            f"Error: Input path {input_path} is not a valid file or directory."
        )
        return

    if not image_files:
        logger.error(f"No image files found in {input_path}.")
        return

    logger.info(f"Found {len(image_files)} images to process.")

    try:
        sam2_processor = SAM2Processor(device)
        sam2_processor.load_model(
            args.model_type, points_per_side=args.points_per_side
        )
    except Exception as e:
        logger.error(
            f"Error initializing SAM2Processor or loading model: {e}",
            exc_info=True,
        )
        return

    for img_path in tqdm(image_files, desc="Processing images"):
        try:
            img = load_image(str(img_path)).astype(np.uint8)
            img_hwc = get_nhwc_image(img)[0]

            sam2_processor.generate_sam_masks(img_hwc)

            # Masks are torch checkpoints; the plugin load dialog accepts *.pt only.
            output_mask_name = f"sam2_mask_{img_path.stem}.pt"
            sam2_processor.save_masks(str(output_dir / output_mask_name))
        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}", exc_info=True)

    logger.info(f"Mask generation complete. Masks saved in {output_dir}")


if __name__ == "__main__":
    main()
