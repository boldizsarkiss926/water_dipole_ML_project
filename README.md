# ML modell készítése vízmolekulák dipólusmomentumának becslésére

Gépi tanulási folyamat vízmolekulák CCSD-szintű dipólusmomentumainak, valamint a dipólusmomentumokhoz tartozó $\Delta$-tanulási korrekciók ($\text{CCSD} - \text{HF}$) becslésére, neurális hálózatok (SchNetPack / PaiNN) alkalmazásával.

## Projekt felépítése

```text
water_ml_project/
├── data/
│   ├── processed/                # Feldolgozott adatokból készített kész adatbázisok és split fájlok
│   ├── raw/                      # Különböző hőmérsékleten vett molekuladinamikai szimulációk
├── configs/                      # SchNetPack .yaml tanítási konfigurációk
├── experiments/                  # Az egyes tanításokhoz tartozó fájlok
├── scripts/
│   ├── _dipole_calculators.py    # Kész modellekhez tartozó dipólusmomentumot számoló függvények
│   ├── s01_water_box.py          # Molekuladinamikai szimuláció (OpenMM)
│   ├── s02_data_extractor.py     # Geometriák kinyerése és dipólusmomentum számolások(PySCF)
│   ├── s03_multitemp_dataset.py  # A water_multitemp_3000.db adatbázis generálásához tartozó script
│   ├── eval_dataset.py           # Adatbázis kiértékelése
│   └── eval_results.py           # A kész modellek kiértékelése több adatbázison
├── .gitignore
├── requirements.txt
└── README.md
```

## Telepítés
1. **Python verzió:**
   - Python 3.10+

2. **Viruális környezet létrehozása:**
   ```bash
   python3 -m venv env
   source env/bin/activate
   ```

3. **Pytorch és Openmm telepítése:**

   [![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)

   [![OpenMM](https://img.shields.io/badge/OpenMM-00599C?style=for-the-badge&logo=python&logoColor=white)](https://docs.openmm.org/latest/userguide/application/01_getting_started.html)

4. **További könyvtárak telepítése:**
   ```bash
   pip install -r requirements.txt
   ```

## Használat

Minden parancsot a projekt gyökérkönyvtárából kell futtatni.

1. **Tanító adatbázisok létrehozása:**

   MD szimuláció futtatása:
   ```bash
   python scripts/s01_water_box.py --temp 300 --num_steps 3000000 --time_step 0.0005
   ```

   Geometriák kinyerése az MD szimulációból és dipólosmomentum számolások:
   ```bash
   python scripts/s02_data_extractor.py --temp 300
   ```

   Statisztikai elemzés a kész adatbázisról:
   ```bash
   python scripts/eval_dataset.py --temp 300
   ```

2. **Tanítás futtatása megadott config fájl alapján:**

   ```bash
   spktrain --config-dir=configs/ --config-name=water_cc_train.yaml -m seed=1,2,3
   ```

3. **Kész modellek tesztelése:**

   ```bash
   python scripts/eval_results.py
   ```

Ha valamelyik program "weights_only = true" szerű hibát dob vissza egy régebbi pytorch verziónál, a következő paranccsal lehet megoldani (csak egy adott terminálra működik):
   ```bash
   export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
   ```