This repository includes models and datasets to train and use as proxies as part of a GFlowNet pipline. The aim is to construct/sample crystal objects with a probability that is porportioanl to the reward calculated from the output of the proxy model. Possible targets include 'formation energy per atom' or 'ionic conductivity',

You can look at training results [here](https://wandb.ai/crystal-gfns?shareProfileType=copy)

## Requirements

The code runs on python>=3.10,<3.14, and the required packages can be installed using uv or pip.

This package should always be installable as

```bash
uv python pin 3.13
uv sync
```

For TOML file installation through pip

```bash
python -m pip install -U pip setuptools wheel ninja
python -m pip install "torch>=2.0.1" --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-build-isolation torch-scatter
pip install .
# or pip install -e .
```

Using the provided requirements file, an older version of DAVE that uses an older set of atomic properties from mendeleev will be used during training. It works with python 3.09 and 3.10

```bash
pip install -r requirements_base.txt
```
Followed by installing Phast and torch-geometric dependencies using
```bash
pip install -r requirements_extra.txt
```

Similarly for the same older python version, if you are experiencing dependencies issues, here is a working configuration:

```bash
python -m pip install torch==2.0.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install torch-scatter torch-geometric -f https://data.pyg.org/whl/torch-2.0.1+cu117.html
pip install torchmetrics torchvision lightning lightning-cloud lightning-utilities black click flake8 matplotlib numpy oauthlib pandas pandocfilters Pillow pymatgen scikit-learn scipy setuptools sympy wandb wheel phast minydra faenet pyxtal
```

## Wandb sweeps

1. **Create a yaml file** (’sweep_wandb.yml’) following the instructions given in https://docs.wandb.ai/guides/sweeps/configuration. It contains the parameters we shall sweep over.
2. **Initiate a wandb sweep** (manually from terminal) with the command:
`wandb sweep path_to_file/sweep_wandb.yml --name=’test’`. Store the **sweep_id**
3. **Launch a sweep agent** using a slurm script with
`sbatch sweep_mlp.sh` which contains `wandb agent --count 5 mila-ocp/ocp/sweep_id`. The count specificies the number of hyperparam settings to test. To launch several agents (i.e. gpus), use `sbtach --array=0-5`.
4. **Visualise** the results in sweeps section of wandb, under the ActiveLearningMaterials repo.

