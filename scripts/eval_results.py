import numpy as np
from schnetpack.data import ASEAtomsData
from tabulate import tabulate

from _dipole_calculators import cc_dipole_calc, delta_dipole_calc


def testing(split_name, dataset_name, cc_model_name, delta_model_name):
    test_split = np.load(f"data/processed/{split_name}")["test_idx"]
    dataset = ASEAtomsData(f"data/processed/{dataset_name}")

    true_cc, pred_cc, pred_delta = [], [], []
    pred_cc_time, pred_delta_time = [], []

    for idx in test_split:
        sample = dataset[int(idx)]
        numbers = sample["_atomic_numbers"].numpy()
        coords = sample["_positions"].numpy()

        cc_dipol, cc_time = cc_dipole_calc(cc_model_name, numbers, coords)
        pred_cc.append(cc_dipol)
        pred_cc_time.append(cc_time)
        

        delta_dipol, time_HF, time_ML = delta_dipole_calc(delta_model_name, numbers, coords)
        pred_delta.append(delta_dipol)
        pred_delta_time.append([time_HF, time_ML])
        

        true_cc.append(sample["cc_dipole_moment"].numpy().squeeze())

    true_cc = np.array(true_cc)
    pred_cc = np.array(pred_cc)
    pred_delta = np.array(pred_delta)
    pred_cc_time = np.array(pred_cc_time)
    pred_delta_time = np.array(pred_delta_time)

    return true_cc, pred_cc, pred_delta, pred_cc_time, pred_delta_time


def error_calc(true, pred):
    err_norm = np.linalg.norm(pred - true, axis=-1)
    true_norm = np.linalg.norm(true, axis=-1)

    rel_err = (err_norm / true_norm) * 100

    return np.mean(rel_err), np.min(rel_err), np.max(rel_err)


def format_cell(mean_err, min_err, max_err):
    return (
        f"mean: {mean_err:.5f}%\n"
        f"min:  {min_err:.5f}%\n"
        f"max:  {max_err:.5f}%"
    )


test_data_list = [
    ["water_3000_split.npz", "water_multitemp_3000.db"],
    ["water_1000K_split.npz", "water_dataset_1000K.db"],
    ["water_10K_split.npz", "water_dataset_10K.db"],
]

model_list = [
    ["cc_dipole_3000", "delta_3000"],
    ["cc_dipole_1000K", "delta_1000K"],
    ["cc_dipole_10K", "delta_10K"],
]

headers = ["Modell"] + [dataset[1] for dataset in test_data_list]
table_rows = []

for models in model_list:
    row_cc = [models[0]]
    row_delta = [models[1]]
    for dataset in test_data_list:
        true_cc, pred_cc, pred_delta, pred_cc_time, pred_delta_time = testing(
            split_name=dataset[0],
            dataset_name=dataset[1],
            cc_model_name=models[0],
            delta_model_name=models[1],
        )
        row_cc.append(format_cell(*error_calc(true_cc, pred_cc)))
        row_delta.append(format_cell(*error_calc(true_cc, pred_delta)))
    table_rows.append(row_cc)
    table_rows.append(row_delta)

print(tabulate(table_rows, headers=headers, tablefmt="grid"))