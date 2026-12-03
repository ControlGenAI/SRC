"""
Convert a folder of PNG/JPEG images to an .npz file with arr_0 array
in the format expected by guided-diffusion/evaluations/evaluator.py.

Usage:
    python tools/imgs_to_npz.py <image_folder> <output.npz> [--max_num N]
"""
import argparse
import os
import pathlib
import numpy as np
from PIL import Image
from tqdm import tqdm

IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".pgm", ".png", ".ppm", ".tif", ".tiff", ".webp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_folder", type=str, help="Folder containing generated images")
    parser.add_argument("output_npz", type=str, help="Output .npz path")
    parser.add_argument("--max_num", type=int, default=None,
                        help="Maximum number of images to include (default: all)")
    args = parser.parse_args()

    folder = pathlib.Path(args.image_folder)
    files = sorted(
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )

    if args.max_num is not None:
        files = files[:args.max_num]

    print(f"Found {len(files)} images in {folder}")
    if len(files) == 0:
        raise ValueError(f"No images found in {folder}")

    # Peek at first image to get size
    first = np.array(Image.open(files[0]).convert("RGB"))
    H, W, C = first.shape

    arr = np.empty((len(files), H, W, C), dtype=np.uint8)
    arr[0] = first
    for i, f in enumerate(tqdm(files[1:], initial=1, total=len(files))):
        img = Image.open(f).convert("RGB")
        arr[i + 1] = np.array(img)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_npz)), exist_ok=True)
    np.savez(args.output_npz, arr_0=arr)
    print(f"Saved {len(files)} images → {args.output_npz}  (shape: {arr.shape})")


if __name__ == "__main__":
    main()
