from schnetpack.interfaces import AtomsConverter
from schnetpack import transform as trn
from ase import Atoms
from pyscf import gto, scf
import numpy as np
from schnetpack.utils.compatibility import load_model
import torch
import time


def cc_dipole_calc(model_name, atomic_numbers, coords):
    t0 = time.perf_counter()

    models = [
        load_model(f"experiments/{model_name}/seed_{seed}/best_inference_model", device="cpu").double()
        for seed in range(1,4)
    ]

    converter = AtomsConverter(
        neighbor_list= trn.ASENeighborList(cutoff=3.0),
        dtype=torch.float64,
        device="cpu"
    )

    #atomic_numbers = [8, 1, 1]
    #coords = np.array([
    #    [ 0.025, -0.015,  0.118],
    #    [-0.040,  0.812, -0.465],   
    #    [ 0.110, -0.735, -0.490],
    #])

    water = Atoms(numbers=atomic_numbers, positions=coords)

    inputs = converter(water)

    with torch.no_grad():
        preds = [np.squeeze(model(inputs)["cc_dipole_moment"]).numpy() for model in models]

    cc_dipole = np.mean(preds, axis=0)

    runtime = time.perf_counter() - t0

    return cc_dipole, runtime



def delta_dipole_calc(model_name, atomic_numbers, coords):
    t0 = time.perf_counter()

    models = [
        load_model(f"experiments/{model_name}/seed_{seed}/best_inference_model", device="cpu").double()
        for seed in range(1,4)
    ]

    converter = AtomsConverter(
        neighbor_list= trn.ASENeighborList(cutoff=3.0),
        dtype=torch.float64,
        device="cpu"
    )

    #atomic_numbers = [8, 1, 1]
    #coords = np.array([
    #    [0.000, 0.000, 0.119],
    #    [0.000, 0.763, -0.477],
    #    [0.000, -0.763, -0.477],
    #])

    water = Atoms(numbers=atomic_numbers, positions=coords)

    inputs = converter(water)

    with torch.no_grad():
        preds = [np.squeeze(model(inputs)["delta"]).numpy() for model in models]

    delta_mu = np.mean(preds, axis=0)

    time_ML = time.perf_counter() - t0


    t0 = time.perf_counter()

    mol = gto.M(
        atom = list(zip(atomic_numbers, coords)),
        basis = "ccpvdz",
        symmetry = True,
        verbose = 0,
    )

    mf = scf.HF(mol)
    mf.verbose = 0
    mf.run()
    hf_dip = mf.dip_moment(unit = "AU", verbose = 0)
    total_dipole_moment = hf_dip + delta_mu

    time_HF = time.perf_counter() - t0

    return total_dipole_moment, time_HF, time_ML