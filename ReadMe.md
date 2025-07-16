# CPLSR

This is the official repository of the CPLSR as described in the "Cross-Domain Few-Shot Learning with Coalescent Projections and Latent Space Reservation" paper.

**This repository is offered for a double-blind review process. Reviewers are requested not to look for snippets externally or try to de-anonymize the authors in accordance with the conference guidelines.**

## Preparing datasets

Follow the instructions of the [BSCD-FSL benchmark's repository](https://github.com/IBM/cdfsl-benchmark) to download the Mini-ImageNet, ChestX, ISIC2018, EuroSAT, and Plant Disease datasets.

You can create the [Mini-ImageNet](https://github.com/yaoyao-liu/mini-imagenet-tools) and [Tiered-ImageNet](https://github.com/yaoyao-liu/tiered-imagenet-tools) from the provided links with the "--image_resize 224" argument.

You can optionally create tar archive from the datasets and put them in the same directories. You should update the configs.py file.

## Creating the conda environment

```bash
    conda create -n CPLSR python=3.12.7 --file requirements.txt
```

```bash
    conda activate CPLSR
```

Install the remaining packages with the following scripts:

```bash
    pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
    pip install einops==0.8.1
    pip install timm==1.0.15
    pip install transformers==4.51.3
    pip install GPUtil==1.4.0
```

## Model

We use the ViT-S/16 from the [DINO repository](https://github.com/facebookresearch/dino) ( [ViT-S/16](https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth)). You must download and save it to the checkpoints directory.

## Running the experiments

All scripts and configuration files are located in the [exp](/exp) directory. After running each phase, the log files and checkpoints will be saved in the outputs directory.

1- To create the pseudo-episodes datasets, run the create_pseudo_episodes_dataset_for_MiniImageNet.sh or create_pseudo_embeddings_dataset_for_TieredImageNet.sh
2- Run the train_Mini-ImageNet_ProtoNet.sh or train_Tiered-ImageNet_ProtoNet.sh to train on the base dataset.
3- Run the test scripts for each experiment after setting the checkpoint paths in the corresponding json files to evaluate the model on the target datasets.

The configurations are set in the JSON files in the configs subdirectories.

For conducting the ablation study of without rotations, you should move the Pseudo-embeddings and statistics files to recreate them.
