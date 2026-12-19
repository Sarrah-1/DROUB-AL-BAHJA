import pandas as pd
from pathlib import Path

# Chemin vers les datasets
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

files = [
    "data.csv",
    "sample_data.csv",
    "marrakech_prices.csv"
]

for file in files:

    print("\n" + "=" * 60)
    print("DATASET :", file)
    print("=" * 60)

    df = pd.read_csv(DATA_DIR / file)

    print("\n1. Dimensions :")
    print(df.shape)

    print("\n2. Colonnes :")
    print(df.columns.tolist())

    print("\n3. Premières lignes :")
    print(df.head())

    print("\n4. Types des données :")
    print(df.dtypes)

    print("\n5. Valeurs manquantes :")
    print(df.isnull().sum())

    print("\n6. Nombre de doublons :")
    print(df.duplicated().sum())

print("\nAnalyse terminée avec succès !")
