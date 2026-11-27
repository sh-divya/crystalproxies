from pathlib import Path
import sys
import warnings

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.io.ase import AseAtomsAdaptor
from ase.optimize import FIRE
from ase.filters import FrechetCellFilter

import torch
import numpy as np
import pandas as pd

from mace.calculators import mace_mp

sys.path.append(str(Path(__file__).parent.parent))
sys.path.append( "/network/scratch/d/divya.sharma/crystals/ehull")
warnings.filterwarnings("ignore", category=UserWarning)

from dave import DavePredictor
from dave.proxies.data import formulae_to_z_tensor
from gflownet.utils.crystals.constants import MP_REFERENCES



ckpt_path = "/network/projects/crystalgfn/ckpts/dave/eform"
data_path = Path("/network/projects/crystalgfn/data/materials_dataset_v6/data/matbench_mp_e_form/")
WRITE_PATH = Path("/network/scratch/d/divya.sharma/crystals/data")


def get_dave_tensors(formula, sg, lp):
    try:
        comp_tensor = formulae_to_z_tensor([formula], 95)
    except AssertionError:
        print(formula)

    sg = torch.tensor([int(sg)], dtype=torch.int32).unsqueeze(0)
    lp = torch.tensor(list(lp), dtype=torch.float32).unsqueeze(0)
    return comp_tensor, sg, lp


def mace_fe(model, sample, relax=False):
    if relax:
        sample = AseAtomsAdaptor.get_atoms(sample)
        sample.calc = model
        sample = FrechetCellFilter(sample)
        opt = FIRE(sample, logfile=None)
        opt.run(fmax=0.01, steps=100)
        sample = AseAtomsAdaptor.get_structure(sample.atoms)

    te = sample.calculate(model).get_potential_energy()
    # elements = sample.composition.get_el_amt_dict()
    # eref = sum([c * MP_REFERENCES[e] for e, c in elements.items()])
    # return (te - eref) / len(list(sample))
    return te


if __name__ == "__main__":

    choice = "mace"
    relax = True
    splits = ["train", "val", "test"]
    WRITE_PATH = WRITE_PATH / f"predicted_{choice}"

    if choice == "dave":
        predictor = DavePredictor(path_to_weights=ckpt_path)
    elif choice == "mace":
        predictor = mace_mp("medium")
    else:
        raise KeyError(f"{choice} other choice for model not available")

    # df = pd.DataFrame(columns=["DAVE", "MACE"]) #, "RMSD", "Original", "dA", "dB", "dC"])
    
    for s in splits:
        csv_path = str(data_path / f"{s}_data.csv")
        data = pd.read_csv(csv_path)
        y = []
        csv_path = WRITE_PATH / f"{s}_data.csv"
        for r, row in data.iterrows():
            # idx = row["Unnamed: 0"]
            cif = row["cif"]
            ogy = row["Eform"]
            # print(struct.composition.get_el_amt_dict())

            if choice == "dave":
                lattice = [float(l) for l in row[["a", "b", "c", "alpha", "beta", "gamma"]].to_list()]
                inp = get_dave_tensors(row["Formulae"], row["Space Group"], lattice)
                c, _, _ = inp
                model = lambda x: predictor(x, scale_input=True).item()
            else:
                struct = Structure.from_str(cif, fmt="cif")
                struct = SpacegroupAnalyzer(struct).get_conventional_standard_structure()
                inp = struct
                elements = struct.composition.get_el_amt_dict()
                model = lambda x: mace_fe(predictor, x, relax)

            # elements = struct.composition.get_el_amt_dict()
            # if len(elements) == 1:
            #     print(list(elements.items()))
            #     out = model(inp)
            #     print(out)
            # if len(c.nonzero(as_tuple=True)[1]) == 1:
            #     print(row["Formulae"])
            #     out = model(inp)
            #     print(out)
            #     y.append(out)

            out = model(inp)
            y.append(out)
        data["Predicted"] = y
        data.to_csv(csv_path)
