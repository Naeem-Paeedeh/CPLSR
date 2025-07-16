#!/bin/bash

clear

# TODO: Set the configurations in the files in the configs directory.
Image_size="224"
Images_dir="data/ChestX/images"
Resized_images_dir="data/ChestX/images_224x224"

python3 scripts/dataset_resizer.py -s ${Image_size} -i ${Images_dir} -o $Resized_images_dir