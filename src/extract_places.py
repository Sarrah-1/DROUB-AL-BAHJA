
import pandas as pd
import json
import re
from pathlib import Path

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
REFERENCE_DIR = BASE_DIR / "references"
DATA_DIR = BASE_DIR / "data" / "processed"

# Lecture du prototype HTML
html_path = REFERENCE_DIR / "orkech_prototype.html"
html = html_path.read_text(encoding="utf-8-sig")

# Rechercher les donnees JSON dans le HTML
match = re.search(r"\bvar\s+D\s*=\s*", html)

if match is None:
    raise ValueError("Donnees du prototype introuvables")

data, _ = json.JSONDecoder().raw_decode(
    html[match.end():]
)

# Recuperation des lieux touristiques
places = []

for item in data["list"]:

    places.append({
        "place_id": item["id"],
        "place_name": item["t"],
        "place_name_fr": item.get("tf", ""),
        "category": item["c"],
        "description": item.get("s", ""),
        "distance": item.get("d", ""),
        "duration": item.get("du", ""),
        "price_details": json.dumps(
            item.get("p", []),
            ensure_ascii=False
        ),
        "source": "ORKECH prototype"
    })

df = pd.DataFrame(places)

# Identifier les descriptions disponibles
df["description_available"] = (
    df["description"].str.strip().ne("")
)

# Sauvegarde du catalogue
df.to_csv(
    DATA_DIR / "places.csv",
    index=False,
    encoding="utf-8-sig"
)

# Affichage des resultats
print("CATALOGUE TOURISTIQUE ORKECH")
print("=" * 50)

print("Nombre total de fiches :", len(df))

print(
    "Fiches avec description :",
    df["description_available"].sum()
)

print(
    "Fiches sans description :",
    (~df["description_available"]).sum()
)

print("\nCategories :")
print(df["category"].value_counts())

print("\nListe des lieux :")
print(df[["place_name", "category"]].to_string(index=False))

print("\nCatalogue cree avec succes !")
# Extraction du catalogue des prix de reference

fair_prices = pd.DataFrame(
    data["radar"],
    columns=[
        "service",
        "min_price",
        "max_price",
        "notes"
    ]
)

fair_prices.to_csv(
    DATA_DIR / "fair_prices.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Catalogue des prix cree avec succes !")