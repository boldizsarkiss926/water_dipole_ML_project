from openmm import *
from openmm import unit
from openmm.app import *
import openmmtools.testsystems as testsystems
from pathlib import Path
import MDAnalysis as mda
import numpy as np
import pandas as pd
import argparse



def water_box(time_step, num_steps, temp):

    base_dir = Path(__file__).resolve().parent.parent
    raw_data_dir = base_dir / "data" / "raw"
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    dcd_file_path = str(raw_data_dir / f"water_box_{temp}K.dcd")
    pdb_file_path = str(raw_data_dir / f"water_box_{temp}K.pdb")
    log_file_path = str(raw_data_dir / f"water_box_{temp}K.csv")

    print("Periódikus víz-doboz előkészítése...")
    # Create a 3 nm cubic box filled with TIP3P explicit water
    waterbox = testsystems.WaterBox(model='tip3p', box_edge=3.0 * unit.nanometer, constrained=False)
    topology = waterbox.topology
    positions = waterbox.positions
    system = waterbox.system

    # Define a Langevin thermostat integrator
    integrator = LangevinMiddleIntegrator(temp * unit.kelvin, 1 / unit.picosecond, time_step * unit.picosecond)

    try:
        platform = Platform.getPlatformByName('CUDA')
        print("Platform: CUDA")
    except Exception:
        platform = Platform.getPlatformByName('CPU')
        print("CUDA nem elérhető, visszaváltás CPU platformra.")
        
    properties = {'Precision': 'mixed'}

    # Initialize simulation (omitting the platform forces OpenMM to pick the best choice for Mac)
    simulation = Simulation(topology, system, integrator, platform, properties)
    simulation.context.setPositions(positions)

    # Minimize energy to clear out atom clashes
    print("Energiaminimalizáció futtatása...")
    simulation.minimizeEnergy()
    # a molekuláknak a kezdeti hőmérsékletét adja meg, alapesetben 0K-ről indulna
    simulation.context.setVelocitiesToTemperature(temp * unit.kelvin)
    # kihagyja az első párezer lépést, amíg biztos be nem áll a hőmérséklet
    simulation.step(5000)

    print("Kezdeti topológia kimentése PDB fájlba...")
    with open(pdb_file_path, 'w') as f:
        PDBFile.writeFile(simulation.topology, simulation.context.getState(getPositions=True).getPositions(), f)
    # Set up data reporters
    simulation.reporters.append(DCDReporter(dcd_file_path, 1000))

    simulation.reporters.append(
        StateDataReporter(
            log_file_path,
            1000,
            step=True,
            potentialEnergy=True,
            temperature=True,
            volume=True,
            density=True
        )
    )

    # Run the production simulation
    print(f"Szimuláció futtatása {temp}K-en...")
    simulation.step(num_steps)

    # csv file gyors ellenőrzés
    print("---Összefoglaló---")
    df = pd.read_csv(f'data/raw/water_box_{temp}K.csv')
    print(df.describe())

    # dcd file gyors statisztikája
    u = mda.Universe(f'data/raw/water_box_{temp}K.pdb', f'data/raw/water_box_{temp}K.dcd')
    print('Frame-ek száma:', len(u.trajectory))
    oh_dists, angles = [], []
    for ts in u.trajectory:
        pos = u.atoms[:3].positions
        v1, v2 = pos[1] - pos[0], pos[2] - pos[0]
        d1, d2 = np.linalg.norm(v1), np.linalg.norm(v2)
        oh_dists.extend([d1, d2])
        cos_t = np.clip(np.dot(v1, v2) / (d1 * d2), -1.0, 1.0)
        angles.append(np.degrees(np.arccos(cos_t)))
    print(f'O-H kötéshossz (Å): min={min(oh_dists):.3f}, max={max(oh_dists):.3f}, átlag={np.mean(oh_dists):.3f}')
    print(f'H-O-H kötészög (°): min={min(angles):.2f}, max={max(angles):.2f}, átlag={np.mean(angles):.2f}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Vízdoboz MD szimuláció futtatása")
    parser.add_argument("--temp", type=float, default=300.0, help="Hőmérséklet Kelvinben")
    parser.add_argument("--num_steps", type=int, default=10000, help="Lépésszám")
    parser.add_argument("--time_step", type=float, default=0.0005, help="Egy lépés hossza pikoszekundumban")

    args = parser.parse_args()
    water_box(temp=int(args.temp), num_steps=args.num_steps, time_step=args.time_step)
