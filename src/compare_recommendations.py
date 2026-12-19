
import pandas as pd
from pathlib import Path
from recommendation_engine_v2 import recommend

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

# Charger les anciens resultats V1
v1 = pd.read_csv(
    OUTPUT_DIR / "recommendation_tests.csv"
)

# Recuperer les memes profils
profiles = v1[
    ["profile", "preferences"]
].drop_duplicates()

all_results = []

# Tester la version V2
for _, profile in profiles.iterrows():

    name = profile["profile"]
    preferences = profile["preferences"]

    results = recommend(preferences, top_n=5)

    print("\n" + "=" * 60)
    print("PROFILE :", name)
    print("=" * 60)

    print("\nVERSION 1 :")

    old_results = v1[v1["profile"] == name]

    print(old_results[
        ["rank", "place_name"]
    ].to_string(index=False))

    print("\nVERSION 2 :")

    for rank, (_, row) in enumerate(
        results.iterrows(), start=1
    ):

        print(
            rank,
            row["place_name"],
            "| Score :",
            round(row["final_score"], 4)
        )

        all_results.append({
            "profile": name,
            "preferences": preferences,
            "rank": rank,
            "place_name": row["place_name"],
            "similarity_score": row["similarity_score"],
            "interest_score": row["interest_score"],
            "final_score": row["final_score"]
        })

# Sauvegarder les resultats V2
v2 = pd.DataFrame(all_results)

v2.to_csv(
    OUTPUT_DIR / "recommendation_tests_v2.csv",
    index=False,
    encoding="utf-8-sig"
)

# Creer un tableau comparatif
comparison = v1[
    ["profile", "rank", "place_name"]
].merge(
    v2[["profile", "rank", "place_name"]],
    on=["profile", "rank"],
    suffixes=("_v1", "_v2")
)

comparison.to_csv(
    OUTPUT_DIR / "recommendation_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nComparaison terminee avec succes !")
print("Nombre de recommandations V1 :", len(v1))
print("Nombre de recommandations V2 :", len(v2))
