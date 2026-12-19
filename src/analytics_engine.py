
import pandas as pd
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

# 1. Charger les datasets

reviews = pd.read_csv(
    DATA_DIR / "reviews_cleaned.csv"
)

prices = pd.read_csv(
    DATA_DIR / "prices_cleaned.csv"
)

places = pd.read_csv(
    DATA_DIR / "places.csv"
)

# 2. Statistiques generales

statistics = {
    "total_reviews": int(len(reviews)),
    "average_rating": round(
        float(reviews["rating"].mean()), 2
    ),
    "total_prices": int(len(prices)),
    "total_catalog_entries": int(len(places))
}

# 3. Distribution des notes

ratings = {
    str(rating): int(count)
    for rating, count in
    reviews["rating"].value_counts().sort_index().items()
}

# 4. Sentiments derives des notes

def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

reviews["sentiment"] = reviews["rating"].apply(
    get_sentiment
)

sentiments = {}

for label, count in reviews["sentiment"].value_counts().items():

    sentiments[label] = {
        "count": int(count),
        "percentage": round(
            float(count / len(reviews) * 100), 2
        )
    }

# 5. Evolution annuelle des avis

reviews["review_date"] = pd.to_datetime(
    reviews["review_date"],
    errors="coerce"
)

reviews["year"] = reviews["review_date"].dt.year

annual_reviews = {
    str(int(year)): int(count)
    for year, count in
    reviews.groupby("year").size().items()
}

# 6. Statistiques des prix

price_stats = prices.groupby("category")["price"].agg(
    ["count", "min", "max", "mean", "median"]
).round(2)

price_statistics = json.loads(
    price_stats.reset_index().to_json(
        orient="records"
    )
)

# 7. Performances des modeles IA

with open(
    OUTPUT_DIR / "model_metrics.json",
    encoding="utf-8-sig"
) as f:
    model_metrics = json.load(f)

# 8. Regrouper toutes les statistiques

dashboard_data = {
    "statistics": statistics,
    "ratings": ratings,
    "sentiments": sentiments,
    "annual_reviews": annual_reviews,
    "price_statistics": price_statistics,
    "model_metrics": model_metrics
}

# 9. Exporter vers JSON

with open(
    OUTPUT_DIR / "dashboard_data.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        dashboard_data,
        f,
        indent=4,
        ensure_ascii=False
    )

print("ORKECH - ANALYTICS ENGINE")
print("=" * 50)

for key, value in statistics.items():
    print(key, ":", value)

print("\nSentiments :", sentiments)
print("\nAnnees disponibles :", list(annual_reviews.keys()))

print("\nDashboard data generated successfully!")
