from s02_data_extractor import extract
from s01_water_box import water_box
from eval_dataset import calculate_statistics
import ase.db
from pathlib import Path

print("Adatok generalasa 273K-en...")
water_box(0.0005, 750000, 273)
print("Adatok kinyerese 273K-en...")
extract(273)

print("Adatok generalasa 300K-en...")
water_box(0.0005, 750000, 300)
print("Adatok kinyerese 300K-en...")
extract(300)

print("Adatok generalasa 350K-en...")
water_box(0.0005, 750000, 350)
print("Adatok kinyerese 350K-en...")
extract(350)

print("Adatok generalasa 400K-en...")
water_box(0.0005, 750000, 400)
print("Adatok kinyerese 400K-en...")
extract(400)


#calculate_statistics(273)
#calculate_statistics(300)
#calculate_statistics(350)
#calculate_statistics(400)

input_databases = [
    "data/processed/water_dataset_273K.db",
    "data/processed/water_dataset_300K.db",
    "data/processed/water_dataset_350K.db",
    "data/processed/water_dataset_400K.db"
]

output_database = "data/processed/water_multitemp_3000.db"

total_added = 0

with ase.db.connect(output_database) as out_db:

    with ase.db.connect(input_databases[0]) as first_db:
        out_db.metadata = first_db.metadata
    print("Metaadatok (mértékegységek) sikeresen beállítva a közös adatbázisban.")
    
    for db_name in input_databases:
        print(f"Olvasás innen: {db_name}")
        count = 0
        with ase.db.connect(db_name) as in_db:
            for row in in_db.select():
                atoms = row.toatoms()
                properties = row.data

                out_db.write(atoms, data=properties, **row.key_value_pairs)
                count += 1
                total_added += 1

        print(f"{count} molekula hozzáadva.")

print(f"Összesen {total_added} molekula került a {output_database} file-ba.")

