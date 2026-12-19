import pandas as pd
from pathlib import Path

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. Nettoyage de data.csv
# ==========================================

print("Nettoyage de data.csv...")

df1 = pd.read_csv(RAW_DIR / "data.csv")

df1 = df1.drop_duplicates()

df1 = df1.rename(columns={
    "review_body": "review_text"
})

# Conversion des notes vers une echelle de 1 a 5
df1["rating"] = df1["rating"] / 10

# Conversion des dates
df1["review_date"] = pd.to_datetime(
    df1["review_date"],
    format="%B %d, %Y",
    errors="coerce"
)

df1["place_name"] = pd.NA
df1["source_dataset"] = "data.csv"

print("Lignes apres suppression des doublons :", len(df1))

# ==========================================
# 2. Nettoyage de sample_data.csv
# ==========================================

print("\nNettoyage de sample_data.csv...")

df2 = pd.read_csv(RAW_DIR / "sample_data.csv")

df2 = df2.drop_duplicates()

df2 = df2.rename(columns={
    "date": "review_date"
})

df2["review_date"] = pd.to_datetime(
    df2["review_date"],
    format="%Y-%m-%d",
    errors="coerce"
)

df2["user_location"] = pd.NA
df2["place_name"] = pd.NA
df2["source_dataset"] = "sample_data.csv"

print("Lignes apres suppression des doublons :", len(df2))

# ==========================================
# 3. Fusion des datasets d'avis
# ==========================================

columns = [
    "place_name",
    "review_text",
    "review_date",
    "rating",
    "user_location",
    "source_dataset"
]

reviews = pd.concat(
    [df1[columns], df2[columns]],
    ignore_index=True
)

# Nettoyage des espaces inutiles
reviews["review_text"] = reviews["review_text"].str.strip()

# Verification des donnees essentielles
valid = (
    reviews["review_text"].notna()
    & reviews["review_text"].ne("")
    & reviews["rating"].isin([1, 2, 3, 4, 5])
    & reviews["review_date"].notna()
)

# Conserver les lignes invalides pour verification
reviews[~valid].to_csv(
    PROCESSED_DIR / "reviews_to_check.csv",
    index=False,
    encoding="utf-8-sig"
)

reviews = reviews[valid].copy()
reviews["rating"] = reviews["rating"].astype(int)

reviews.to_csv(
    PROCESSED_DIR / "reviews_cleaned.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 4. Nettoyage des prix
# ==========================================

print("\nNettoyage de marrakech_prices.csv...")

prices = pd.read_csv(RAW_DIR / "marrakech_prices.csv")

prices = prices.dropna(how="all")
prices = prices.drop_duplicates()

prices["price"] = pd.to_numeric(
    prices["price"],
    errors="coerce"
)

prices = prices.dropna(
    subset=["item_name", "price", "currency"]
)

prices = prices[prices["price"] >= 0]

prices.to_csv(
    PROCESSED_DIR / "prices_cleaned.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 5. Resultats
# ==========================================

print("\n" + "=" * 50)
print("RESULTATS DU NETTOYAGE")
print("=" * 50)

print("Nombre total d'avis :", len(reviews))
print("Nombre de prix :", len(prices))

print("\nDistribution des notes :")
print(reviews["rating"].value_counts().sort_index())

print("\nDistribution des avis par source :")
print(reviews["source_dataset"].value_counts())

print("\nDevises disponibles :")
print(prices["currency"].value_counts())

print("\nNombre d'avis a verifier :", (~valid).sum())

print("\nNettoyage termine avec succes !")
