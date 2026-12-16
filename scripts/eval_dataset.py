import matplotlib
matplotlib.use("Agg")  # GUI nélküli mentéshez (Linux/WSL)
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from schnetpack.data import ASEAtomsData
from pathlib import Path
import torch
import argparse


def get_bond_data(temp):
    base_dir = Path(__file__).resolve().parent.parent
    db_path = str(base_dir / "data" / "processed"/ f"water_dataset_{temp}K.db")
    print(f"Adatbázis betöltése: {db_path}")
    dataset = ASEAtomsData(db_path)

    bond_length_1 = []
    bond_length_2 = []
    bond_angles = []

    for i in tqdm(range(len(dataset)), f"Adatok feldolgozása ({temp})..."):
        data = dataset[i]

        pos = data["_positions"]

        v1 = pos[1] - pos[0]
        v2 = pos[2] - pos[0]

        d1 = torch.norm(v1)
        d2 = torch.norm(v2)
        bond_length_1.append(d1.item())
        bond_length_2.append(d2.item())

        cos_theta = torch.dot(v1, v2) / (d1 * d2)
        cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
        angle = torch.acos(cos_theta) * (180.0 / torch.pi)
        bond_angles.append(angle.item())

    return np.array(bond_length_1), np.array(bond_length_2), np.array(bond_angles)


def plot_water_geometry(oh1_lengths, oh2_lengths, hoh_angles, output_path="geometry_dist.png", title="Vízmolekula geometria eloszlása"):
    
    oh1 = np.asarray(oh1_lengths)
    oh2 = np.asarray(oh2_lengths)
    ang = np.asarray(hoh_angles)

    fig = plt.figure(figsize=(12, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)

    ax_oh1 = fig.add_subplot(gs[0, 0])
    ax_oh2 = fig.add_subplot(gs[0, 1], sharex=ax_oh1, sharey=ax_oh1)
    ax_ang = fig.add_subplot(gs[1, :])

    # --- 1. Bal felső: O-H1 kötéshossz ---
    ax_oh1.hist(oh1, bins=50, density=False, color="#1f77b4", alpha=0.75, edgecolor="black", linewidth=0.5)
    ax_oh1.axvline(oh1.mean(), color="red", linestyle="--", linewidth=1.5, label=f"Átlag: {oh1.mean():.4f} Å\nSzórás: {oh1.std():.4f} Å")
    ax_oh1.set_title("O–H(1) kötéshossz eloszlása")
    ax_oh1.set_xlabel("Kötéshossz (Å)")
    ax_oh1.set_ylabel("Darabszám (db)")
    ax_oh1.grid(True, linestyle=":", alpha=0.6)
    ax_oh1.legend()

    # --- 2. Jobb felső: O-H2 kötéshossz ---
    ax_oh2.hist(oh2, bins=50, density=False, color="#2ca02c", alpha=0.75, edgecolor="black", linewidth=0.5)
    ax_oh2.axvline(oh2.mean(), color="red", linestyle="--", linewidth=1.5, label=f"Átlag: {oh2.mean():.4f} Å\nSzórás: {oh2.std():.4f} Å")
    ax_oh2.set_title("O–H(2) kötéshossz eloszlása")
    ax_oh2.set_xlabel("Kötéshossz (Å)")
    ax_oh2.set_ylabel("Darabszám (db)")
    ax_oh2.grid(True, linestyle=":", alpha=0.6)
    ax_oh2.legend()

    # --- 3. Alsó (teljes szélesség): H-O-H kötésszög ---
    ax_ang.hist(ang, bins=60, density=False, color="#ff7f0e", alpha=0.75, edgecolor="black", linewidth=0.5)
    ax_ang.axvline(ang.mean(), color="red", linestyle="--", linewidth=1.5, label=f"Átlag: {ang.mean():.2f}°\nSzórás: {ang.std():.2f}°")
    ax_ang.set_title("H–O–H kötésszög eloszlása")
    ax_ang.set_xlabel("Kötésszög (°)")
    ax_ang.set_ylabel("Darabszám (db)")
    ax_ang.grid(True, linestyle=":", alpha=0.6)
    ax_ang.legend()

    fig.suptitle(f"{title} | N = {len(oh1)}", fontsize=14, fontweight="bold")
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Ábra elmentve: {output_path}")



if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Adatbázis kiértékelése")
    parser.add_argument("--temp", type=float, default=300.0, help="Hőmérséklet Kelvinben")

    args = parser.parse_args()
    temp = int(args.temp)
    d1, d2, ang = get_bond_data(temp)

    plot_water_geometry(
        oh1_lengths=d1,
        oh2_lengths=d2,
        hoh_angles=ang,
        output_path=f"water_geometry_{temp}K.png",
        title=f"Vízmolekula geometria eloszlása ({temp} K)"
    )