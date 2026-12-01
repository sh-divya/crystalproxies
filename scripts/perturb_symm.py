import re
from pathlib import Path
import yaml
import sys
import warnings
from fractions import Fraction

from pymatgen.core import Structure, Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pyxtal.symmetry import Wyckoff_position as WP, Group
# from pyxtal.lattice import Lattice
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
# LP_NOISE_PERCENT = 0.20
# COORD_NOISE_MAG = 2.0
NOISE_LEVEL = 0.5
rng = np.random.default_rng(seed=int(SEED))


spg_data = "/network/scratch/d/divya.sharma/crystals/data/crystallograpy/yaml/space_groups.yaml"
wyckoff_data = "/network/scratch/d/divya.sharma/crystals/gflownet-dev/gflownet/envs/crystals/wyckoff.yaml"

ckpt_path = "/network/projects/crystalgfn/ckpts/dave/eform"
data_path = Path("/network/projects/crystalgfn/data/materials_dataset_v6/data/matbench_mp_e_form/")
CSV_PATH = str(data_path / "train_data.csv")
WRITE_PATH = Path("/network/scratch/d/divya.sharma/crystals/data")

SPG_DB = yaml.safe_load(open(spg_data, "r"))
WYCKOFF_DB = yaml.safe_load(open(wyckoff_data, "r"))

LETTER_TO_IDX = {
    "a": -1, "b": -2, "c": -3, "d": -4, "e": -5, "f": -6, "g": -7, 
    "h": -8, "i": -9, "j": -10, "k": -11, "l": -12, "m": -13, "n": -14,
    "o": -15, "p": -16, "q": -17, "r": -18, "s": -19, "t": -20,
    "u": -21, "v": -22, "w": -23, "x": -24, "y": -25, "z": -26, "A":-27
}

IDX_TO_LETTER = {v: k for k, v in LETTER_TO_IDX.items()} # reverse alphabetic following the international tables

def pos_components(pos_str):
    xyz = pos_str.strip(" ").split(",")
    components = {i: {"free": False, "lattice": False} for i in "xyz"}
    for i, l in zip("xyz", xyz):
        try:
            frac = float(Fraction(re.findall(r"\d+/\d+", l)[0]))
            components[i]["lattice"] = frac
        except IndexError:
            continue
        free = any(v in l for v in "xyz")
        components[i]["free"] = free

    return components


def get_pos_dof(wyckoff_idx, spg):
    orbits = {}
    wyckoff_idx = [int(w.strip("()").split(",")[-1]) for w in wyckoff_idx.split("-")]
    wp = SPG_DB[spg]["wyckoff_positions"]
    num_wp = len(wp)

    for i in wyckoff_idx:
        wpi = wp.index(i)
        wpi = wpi - num_wp
        orbits[IDX_TO_LETTER[wpi]] =  pos_components(WYCKOFF_DB[i]["positions"][0])

    # wp_map = {WYCKOFF_DB[i]["name"]} 
    # for w in wp:

    # print(orbits)
    return orbits


def mutate(lattice):
    """
    Mutate the lattice object
    """
    # rand = 1 + degree * (lattice.random_state.random(6) - 0.5)
    # print(lattice.get_para())
    rand = np.random.normal(lattice.get_para(), scale=NOISE_LEVEL)
    a, b, c, alpha, beta, gamma = rand
    alpha = np.degrees(alpha)
    beta = np.degrees(beta)
    gamma = np.degrees(gamma)

    # a = a0 * rand[0]
    # b = b0 * rand[1]
    # c = c0 * rand[2]
    # alpha = np.degrees(alpha0 * rand[3])
    # beta = np.degrees(beta0 * rand[4])
    # gamma = np.degrees(gamma0 * rand[5])
    ltype = lattice.ltype

    if lattice.ltype in ["cubic"]:
        lat_para = (a, a, a, 90, 90, 90)
    elif ltype in ["hexagonal", "trigonal"]:
        lat_para = (a, a, c, 90, 90, 120)
    elif ltype in ["tetragonal"]:
        lat_para = (a, a, c, 90, 90, 90)
    elif ltype in ["orthorhombic"]:
        lat_para = (a, b, c, 90, 90, 90)
    elif ltype in ["monoclinic"]:
        lat_para = (a, b, c, 90, beta, 90)
    elif ltype in ["triclinic"]:
        lat_para = (a, b, c, alpha, beta, gamma)
    else:
        raise ValueError(f"ltype {ltype:s} is not supported")
    return lat_para


def add_site_noise(coord, frac_coord, lattice_lengths):
    new_coord = np.random.normal(coord, scale=NOISE_LEVEL)
    print(new_coord)
    print(coord)
    delta = new_coord - coord
    frac_delta = delta / coord
    new_frac = frac_coord + frac_delta

    return new_frac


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

    model = DavePredictor(path_to_weights=ckpt_path)
    data = pd.read_csv(CSV_PATH, index_col=0)[:10]
    pyx = pyxtal()
    mace_model = mace_mp("small")
    # match = StructureMatcher(0.2, stol=5)

    df = pd.DataFrame(columns=["DAVE", "MACE"]) #, "RMSD", "Original", "dA", "dB", "dC"])

    for r, row in data.iterrows():
        idx = row["Unnamed: 0"]
        cif = row["cif"]
        ogy = row["Eform"]
        wp = row["Wyckoff"]
        spg = row["Space Group"]

        struct = Structure.from_str(cif, fmt="cif")
        sga = SpacegroupAnalyzer(struct) # .get_conventional_standard_structure()
        # struct = sga.get_conventional_standard_structure()
        rs = sga.get_refined_structure()
        sga = SpacegroupAnalyzer(rs)
        symm = sga.get_symmetrized_structure()
        print(spg)
        dof = get_pos_dof(wp, spg)
        sg_obj = Group(int(spg))

        pyx.from_seed(seed=struct)
        new_lat_para = mutate(pyx.lattice)
        new_lattice = Lattice.from_parameters(*new_lat_para)


        species = []
        perturbed_coords = []

        print(symm.wyckoff_symbols)
        for f, s in zip(symm.wyckoff_symbols, symm.equivalent_sites):
            one = s[0]
            for c, val in dof[f[-1]].items():
                if val["free"]:
                    new_frac = add_site_noise(one.coords, one.frac_coords)
                    print(new_frac)
                else:
                    new_frac = one.frac_coords
            wp = sg_obj.get_wp_by_letter(f[-1])


            new_coords = wp.get_all_positions(new_frac)
            num_species = [s[0].specie] * len(new_coords)
        
            species.extend(num_species)
            perturbed_coords.extend(new_coords)

        new_struct = Structure(new_lattice, species, perturbed_coords)

        # dave_inp = get_dave_tensors(row["Formulae"], spg, list(new_lat_para))
        # dave_out = model(dave_inp, scale_input=True).item()
        
        # mace_out = mace_fe(mace_model, new_struct)
        # print("After", mace_out)
        # df.loc[len(df)] = [dave_out, mace_out]

    # df.to_csv(WRITE_PATH / f"perturb_lp{int(LP_NOISE_PERCENT * 100)}.csv")
    # df.to_csv(WRITE_PATH / f"perturb_lp0.csv")
