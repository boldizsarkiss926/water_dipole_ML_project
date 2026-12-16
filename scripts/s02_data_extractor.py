import MDAnalysis as mda
import numpy as np
from ase import Atoms
from schnetpack.data import ASEAtomsData
from pathlib import Path
from tqdm import tqdm
import pyscf
from pyscf import gto, scf, cc, lib
import argparse



def calculation(atom_list):
    mol = gto.M(
        atom = atom_list,  # in Angstrom
        basis = 'ccpvdz',
        symmetry = True,
        verbose = 0
    )
    # Hartree-Fock referencia számolás (MO-k)
    mf = scf.HF(mol)
    mf.verbose = 0
    mf.run()

    hf_dip = mf.dip_moment(unit="AU", verbose=0)
    pop, chg = mf.mulliken_pop(verbose=0)

    # CCSD számolás HF pályákkal
    mycc = cc.CCSD(mf).set_frozen()
    mycc.verbose = 0
    mycc.run()
    
    # CCSD Sűrűségmátrix számítása
    dm1 = mycc.make_rdm1()
    
    # Dipól integrálok számítása AO bázisban
    #print('Calculating dipole moment components...')
    dip_ints_AO = -mol.intor('int1e_r', comp = 3) # kell-e a mínusz az elejére?

    # Dipól AO integrálok transzformálása MO bázisra
    dip_ints_MO = np.zeros_like(dip_ints_AO)
    for i in range(dip_ints_AO.shape[0]):
        dip_ints_MO[i] = np.dot(mf.mo_coeff.T, np.dot(dip_ints_AO[i], mf.mo_coeff))
    
    # Mag járulékok a dipólusmomentumhoz
    #print('Attaining nuclear charges and coordinates...')
    charges = mol.atom_charges()
    coords  = mol.atom_coords()
    nucl_dip = lib.einsum('i,ix->x', charges, coords)
    
    # Dipólusmomentum számítása
    cc_dip = pyscf.lib.einsum("xqr,qr->x", dip_ints_MO, dm1) + nucl_dip

    return chg, hf_dip, cc_dip

def extract(temp):

    base_dir = Path(__file__).resolve().parent.parent
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    pdb_path = str(raw_dir / f"water_box_{temp}K.pdb")
    dcd_path = str(raw_dir / f"water_box_{temp}K.dcd")
    db_path = str(processed_dir / f"water_dataset_{temp}K.db")

    print(f"Adatok beolvasasa: {dcd_path} ...")

    box = mda.Universe(pdb_path, dcd_path)

    target_atoms = box.atoms[:3]
    

    ase_atom_list = []
    property_list = []

    print("Koordináták feldolgozása és adatbázis felépítése...")

    for ts in tqdm(box.trajectory, desc="Adatok kinyerése és kvantumkémiai számolások..."):
        

    
        symbols = target_atoms.elements
        positions = target_atoms.positions
        atom_list = [[sym, pos] for sym, pos in zip(symbols, positions)]

        
        mulliken_charges, hf_dipole_vector, cc_dipole_vector = calculation(atom_list)
        
        delta = cc_dipole_vector - hf_dipole_vector
        
        reshaped_charges = np.array(mulliken_charges).reshape(-1, 1)
        reshaped_hf_dipole_vector = np.array(hf_dipole_vector).reshape(1, 3)
        reshaped_cc_dipole_vector = np.array(cc_dipole_vector).reshape(1, 3)
        reshaped_delta = np.array(delta).reshape(1, 3)
        
        
        properties = {
            "Mulliken_charges" : reshaped_charges,
            "hf_dipole_moment" : reshaped_hf_dipole_vector,
            "cc_dipole_moment" : reshaped_cc_dipole_vector,
            "delta" : reshaped_delta
        }

        ase_atoms = Atoms(positions=positions, symbols=symbols)

        ase_atoms.info["temp"] = temp

        property_list.append(properties)
        ase_atom_list.append(ase_atoms)

    print("Tulajdonságok: ", property_list[0])

    if Path(db_path).exists():
        Path(db_path).unlink()

    new_dataset = ASEAtomsData.create(
        db_path,
        distance_unit="Ang",
        property_unit_dict={
            "Mulliken_charges": 1,
            "hf_dipole_moment" : 1,
            "cc_dipole_moment" : 1,
            "delta" : 1
        },
    )

    new_dataset.add_systems(property_list, ase_atom_list)

    print("Referencia-számolások száma: ", len(new_dataset))

    print("Elérhető tulajdonságok:")
    for p in new_dataset.available_properties:
        print("-", p)
    print()

    example = new_dataset[0]
    print("A 0 indexű molekula tulajdonságai:")
    for k, v in example.items():
        print("-", k, ":", v.shape)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Adatbázis generálása")
    parser.add_argument("--temp", type=float, default=300.0, help="Hőmérséklet Kelvinben")

    args = parser.parse_args()
    extract(temp=int(args.temp))