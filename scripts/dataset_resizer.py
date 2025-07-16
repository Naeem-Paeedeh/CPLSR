#!/usr/bin/python

# We modified the code from https://github.com/asrafulashiq/dynamic-cdfsl

# This program creates another directory containing all files and subdirectories in the source directory, but it resizes
# images to the specified value. If an image is not square, it crops the center of the image without padding to maintain
# the aspect ratio.

import argparse
import os
from PIL import Image
import PIL
from tqdm import tqdm
from joblib import Parallel, delayed
import shutil

isFile = os.path.isfile


def parse_str_bool(x):
    if isinstance(x, bool):
        return x
    x = x.lower()
    if x in ('yes', 'y', 'true', 't', '1'):
        return True
    elif x in ('no', 'y', 'false', 'f', '0'):
        return False
    else:
        msg = 'Boolean value is expected!'
        # logger.exception(msg)
        raise argparse.ArgumentTypeError(msg)


def is_image_file(full_inp_path: str) -> bool:
    path_lc = full_inp_path.lower()
    if path_lc.endswith('.jpg') or path_lc.endswith('.jpeg') or path_lc.endswith('.png'):
        return True
    else:
        return False


def fn_loop(base_inp_path: str, base_out_path: str, file_or_dir: str, new_size: int,
            crop_to_square_before_resizing: bool):      # crop_to_square_before_resizing for correct aspect ratio
    full_inp_path = os.path.join(base_inp_path, file_or_dir)
    full_out_path = os.path.join(base_out_path, file_or_dir)
    if isFile(full_inp_path):
        if is_image_file(full_inp_path):
            convert(full_inp_path, full_out_path, new_size, crop_to_square_before_resizing)
        else:   # Copy other files
            try:
                shutil.copyfile(full_inp_path, full_out_path)
            except Exception:
                raise f"Error occurred while copying \"{full_inp_path}\" file to \"{full_out_path}\"."
    else:
        os.makedirs(full_out_path, exist_ok=True)  # We create the same subdirectory in the output tree
        for sub in os.listdir(full_inp_path):
            fn_loop(full_inp_path, full_out_path, sub, new_size, crop_to_square_before_resizing)


def crop_to_square(image: PIL.Image.Image) -> PIL.Image.Image:
    size = image.size
    if size[0] <= size[1]:
        upper = (size[1] - size[0]) // 2
        cropped = image.crop((0, upper, size[0], upper + size[0]))
    else:
        left = (size[0] - size[1]) // 2
        cropped = image.crop((left, 0, left + size[1], size[1]))
    return cropped


def convert(input_file_path: str, output_file_path: str, new_size: int, crop_to_square_before_resizing: bool):
    _, input_file_name = os.path.split("input_file_path")
    # stem = os.path.splitext(input_file_name)[0]

    try:
        image = Image.open(input_file_path).convert('RGB')
    except PIL.UnidentifiedImageError:
        print(f"i/o error: {input_file_path} ")
        return
    if crop_to_square_before_resizing:
        image = crop_to_square(image)
    image = image.resize((new_size, new_size))
    image.save(output_file_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp_path", "-i", type=str, default=None)
    parser.add_argument("--out_path", "-o", type=str, default=None)
    parser.add_argument("--new_size", "-s", type=int, default=224)
    parser.add_argument("--crop_to_square", "-c", type=parse_str_bool, default='yes')
    parser.add_argument("--n_jobs", "-j", type=int, default=-2)   # -2 -> We keep one core free
    args = parser.parse_args()

    inp_path = os.path.expanduser(args.inp_path)
    out_path = os.path.expanduser(args.out_path)
    
    if not os.path.isdir(inp_path):
        print(f"{inp_path} directory does not exist!")

    assert inp_path != out_path

    # We won't continue the process if the output directory exists.
    os.makedirs(out_path, exist_ok=False)

    Parallel(args.n_jobs)(
        delayed(fn_loop)(args.inp_path,
                         args.out_path,
                         file_or_dir,
                         args.new_size,
                         args.crop_to_square
                         ) for file_or_dir in tqdm(os.listdir(inp_path))
    )
