import pandas as pd
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# 1. Charger le catalogue des prix de reference

prices = pd.read_csv(
    DATA_DIR / "fair_prices.csv",
    encoding="utf-8-sig",
    keep_default_na=False
)

# 2. Fonction d'evaluation du prix

def evaluate_price(service, offered_price):

    if not math.isfinite(offered_price) or offered_price < 0:
        raise ValueError("Prix invalide")

    selected = prices[prices["service"] == service]

    if selected.empty:
        return {"verdict": "Unknown service"}

    row = selected.iloc[0]

    minimum = float(row["min_price"])
    maximum = float(row["max_price"])

    if offered_price < minimum:
        verdict = "Below reference range"

    elif offered_price <= maximum * 1.15:
        verdict = "Fair Price"

    elif offered_price <= maximum * 1.50:
        verdict = "A bit high"

    else:
        verdict = "Too expensive"

    return {
        "service": service,
        "offered_price": offered_price,
        "min_price": minimum,
        "max_price": maximum,
        "verdict": verdict,
        "notes": row["notes"]
    }


# 3. Test interactif

if __name__ == "__main__":

    print("DROUB AL BAHJA - FAIR PRICE RADAR")
    print("=" * 60)

    print("Services disponibles :", len(prices))

    for i, row in prices.iterrows():
        print(f"{i + 1}. {row['service']}")

    choice = int(input("\nChoose a service number: "))

    if not 1 <= choice <= len(prices):
        raise ValueError("Service invalide")

    service = prices.iloc[choice - 1]["service"]

    offered_price = float(
        input("Enter the offered price in MAD: ")
    )

    result = evaluate_price(service, offered_price)

    print("\nPRICE ANALYSIS")
    print("=" * 60)

    for key, value in result.items():
        print(key, ":", value)