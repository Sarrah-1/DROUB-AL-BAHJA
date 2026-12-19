
import pandas as pd
import json
import re
import math
from pathlib import Path

from recommendation_engine_v2 import recommend as recommend_v2

BASE_DIR = Path(__file__).resolve().parent.parent

places = pd.read_csv(
    BASE_DIR / "data" / "processed" / "places.csv"
)

# ==========================================
# 1. Extraction des prix disponibles
# ==========================================

def extract_price(price_details):

    try:
        details = json.loads(price_details)
    except (ValueError, TypeError):
        return None, None, None

    offers = []

    for item in details:

        offer_name = item[0]
        price_text = str(item[1])

        # Exclure les tarifs de transport seuls
        if "one way" in offer_name.lower():
            continue

        numbers = re.findall(
            r"\d+(?:\.\d+)?",
            price_text
        )

        if numbers:
            minimum = float(numbers[0])

            offers.append((
                minimum,
                offer_name,
                price_text
            ))

    if not offers:
        return None, None, None

    return min(offers, key=lambda x: x[0])


# ==========================================
# 2. Preparation des prix
# ==========================================

places[
    ["min_price", "price_offer", "original_price"]
] = places["price_details"].apply(
    lambda x: pd.Series(extract_price(x))
)

# ==========================================
# 3. Recommandation selon le budget
# ==========================================

def recommend_with_budget(
    preferences,
    budget,
    top_n=5
):

    if not math.isfinite(budget) or budget < 0:
        raise ValueError("Budget invalide")

    # Recuperer toutes les recommandations V2
    results = recommend_v2(
        preferences,
        top_n=len(places)
    )

    # Ajouter les prix du catalogue
    results = results.merge(
        places[[
            "place_name",
            "min_price",
            "price_offer",
            "original_price"
        ]],
        on="place_name",
        how="left"
    )

    # Exclure les prix inconnus
    results = results[
        results["min_price"].notna()
    ]

    # Garder les prix de depart dans le budget
    results = results[
        results["min_price"] <= budget
    ]

    # Trier selon la pertinence
    results = results.sort_values(
        "final_score",
        ascending=False
    )

    return results.head(top_n)


# ==========================================
# 4. Test manuel
# ==========================================

if __name__ == "__main__":

    preferences = input(
        "\nEnter your travel preferences: "
    )

    budget = float(
        input("Enter your budget in MAD: ")
    )

    results = recommend_with_budget(
        preferences,
        budget
    )

    print("\nTOP RECOMMENDATIONS - V3")
    print("=" * 60)

    if results.empty:
        print("No matching offers with known prices.")

    else:
        for i, (_, row) in enumerate(
            results.iterrows(), start=1
        ):

            print(f"\n{i}. {row['place_name']}")
            print("Offer :", row["price_offer"])
            print("Price :", row["original_price"], "MAD")
            print("Minimum price :", row["min_price"], "MAD")
            print("Score :", round(row["final_score"], 4))
            print("-" * 60)

    print("\nPrices are indicative, not total trip costs.")
