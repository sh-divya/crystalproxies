from pathlib import Path
import yaml
import sys
import warnings

from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pyxtal import pyxtal

import torch
import numpy as np
import pandas as pd

from mace.calculators import mace_mp

sys.path.append(str(Path(__file__).parent.parent))
sys.path.append( "/network/scratch/d/divya.sharma/crystals/gflownet-dev")
warnings.filterwarnings("ignore", category=UserWarning)

from dave import DavePredictor
from dave.proxies.data import formulae_to_z_tensor
from gflownet.utils.crystals.constants import MP_REFERENCES

SEED = 12345
LP_NOISE_PERCENT = 0.20
COORD_NOISE_MAG = 2.0

spg_data = "/network/scratch/d/divya.sharma/crystals/data/crystallograpy/yaml/space_groups.yaml"
wyckoff_data = "/network/scratch/d/divya.sharma/crystals/gflownet-dev/gflownet/envs/crystals/wyckoff.yaml"

ckpt_path = "/network/projects/crystalgfn/ckpts/dave/eform"
data_path = Path("/network/projects/crystalgfn/data/materials_dataset_v6/data/matbench_mp_e_form/")
CSV_PATH = str(data_path / "train_data.csv")
WRITE_PATH = Path("/network/scratch/d/divya.sharma/crystals/data")

SPG_DB = yaml.safe_load(open(spg_data, "r"))
WYCKOFF_DB = yaml.safe_load(open(wyckoff_data, "r"))

def get_dave_tensors(formula, sg, lp):
    try:
        comp_tensor = formulae_to_z_tensor([formula], 95)
    except AssertionError:
        print(formula)

    sg = torch.tensor([int(sg)], dtype=torch.int32).unsqueeze(0)
    lp = torch.tensor(list(lp), dtype=torch.float32).unsqueeze(0)
    return comp_tensor, sg, lp


def mace_fe(model, sample):
    te = sample.calculate(model).get_potential_energy()
    elements = sample.composition.get_el_amt_dict()
    eref = sum([c * MP_REFERENCES[e] for e, c in elements.items()])
    return (te - eref) / len(list(sample))


if __name__ == "__main__":

    rng = np.random.default_rng(seed=int(SEED))

    model = DavePredictor(path_to_weights=ckpt_path)
    data = pd.read_csv(CSV_PATH, index_col=0)[:10]
    np.random.sample()
    pyx = pyxtal()
    mace_model = mace_mp("medium")
    match = StructureMatcher(0.2, stol=5)

    df = pd.DataFrame(columns=["DAVE", "MACE"]) #, "RMSD", "Original", "dA", "dB", "dC"])
    
    for r, row in data.iterrows():
        idx = row["Unnamed: 0"]
        cif = row["cif"]
        ogy = row["Eform"]
        struct = Structure.from_str(cif, fmt="cif")
        struct = SpacegroupAnalyzer(struct).get_conventional_standard_structure()
        # print(struct.composition.get_el_amt_dict())
        # symmObj = SpacegroupAnalyzer(refined_struct).get_symmetrized_structure()
        # sg = row["Space Group"]
        # lattice_dof = get_lattice_dof(int(sg))

        # pyx.from_seed(seed=struct)
        # pyx.apply_perturbation(LP_NOISE_PERCENT, COORD_NOISE_MAG)
        # new_str = pyx.to_pymatgen()
        new_str = struct

        # print(struct.lattice.parameters)
        # print(new_str.lattice.parameters)

        # print(match.get_rms_dist(struct, new_str))



        dave_inp = get_dave_tensors(row["Formulae"], row["Space Group"], list(new_str.lattice.parameters))
        dave_out = model(dave_inp, scale_input=True).item()
        # print("OG", ogy)
        # print("Before", mace_fe(mace_model, struct))
        mace_out = mace_fe(mace_model, new_str)
        # print("After", mace_out)
        # df.loc[len(df)] = [dave_out, mace_out]

    # df.to_csv(WRITE_PATH / f"perturb_lp{int(LP_NOISE_PERCENT * 100)}.csv")
    df.to_csv(WRITE_PATH / f"perturb_lp0_only10.csv")
    # df.to_csv(WRITE_PATH / f"tmp.csv")