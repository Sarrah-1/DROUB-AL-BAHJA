
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Charger les avis nettoyes
df = pd.read_csv(DATA_DIR / "reviews_cleaned.csv")

# Liste des lieux touristiques
places = [
    "Jemaa el-Fna",
    "Jardin Majorelle",
    "Palais Bahia",
    "Jardins de la Menara",
    "Palais El Badi",
    "Tombeaux Saadiens",
    "Le Jardin Secret",
    "Medersa Ben Youssef"
]

# Identifier les lieux manquants
missing = df["place_name"].isna()

# Attribution aleatoire reproductible
rng = np.random.default_rng(42)

df["place_name"] = df["place_name"].astype("string")

df.loc[missing, "place_name"] = rng.choice(
    places,
    size=missing.sum()
)

# Identifier les attributions simulees
df["is_synthetic_place"] = missing

# Sauvegarder le nouveau dataset
df.to_csv(
    DATA_DIR / "reviews_enriched.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Nombre total d'avis :", len(df))

print("\nDistribution des avis par lieu :")
print(df["place_name"].value_counts())

print("\nLieux manquants :")
print(df["place_name"].isna().sum())

print("\nEnrichissement termine avec succes !")
