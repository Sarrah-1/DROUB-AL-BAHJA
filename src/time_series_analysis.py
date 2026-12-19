
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

# 1. Charger les donnees

df = pd.read_csv(DATA_DIR / "reviews_cleaned.csv")

df["review_date"] = pd.to_datetime(
    df["review_date"],
    errors="coerce"
)

df = df.dropna(subset=["review_date"]).copy()

df["year"] = df["review_date"].dt.year
df["month"] = df["review_date"].dt.month

# 2. Classification selon les notes

def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df["sentiment"] = df["rating"].apply(get_sentiment)

# 3. Statistiques annuelles

annual = df.groupby("year").agg(
    total_reviews=("rating", "size"),
    average_rating=("rating", "mean")
).round(2)

annual.to_csv(
    OUTPUT_DIR / "annual_statistics.csv"
)

print("ANNUAL TOURIST REVIEW STATISTICS")
print("=" * 60)
print(annual)

# 4. Evolution du nombre d'avis

plt.figure(figsize=(12, 5))

annual["total_reviews"].plot(
    marker="o",
    color="#C8692A",
    linewidth=2
)

plt.title("Annual Evolution of Tourist Reviews")
plt.xlabel("Year")
plt.ylabel("Number of Reviews")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "annual_review_trends.png",
    dpi=300
)

plt.close()

# 5. Evolution de la note moyenne

plt.figure(figsize=(12, 5))

annual["average_rating"].plot(
    marker="o",
    color="#2F7F7A",
    linewidth=2
)

plt.title("Average Tourist Rating Over Time")
plt.xlabel("Year")
plt.ylabel("Average Rating")
plt.ylim(1, 5)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "annual_rating_trends.png",
    dpi=300
)

plt.close()

# 6. Evolution des sentiments

sentiment_trends = pd.crosstab(
    df["year"],
    df["sentiment"],
    normalize="index"
) * 100

sentiment_trends = sentiment_trends.round(2)

sentiment_trends.to_csv(
    OUTPUT_DIR / "annual_sentiment_statistics.csv"
)

sentiment_trends.plot(
    figsize=(12, 6),
    marker="o",
    color={
        "Positive": "#2F7F7A",
        "Neutral": "#E8B44F",
        "Negative": "#C95D50"
    }
)

plt.title("Rating-Based Sentiment Trends")
plt.xlabel("Year")
plt.ylabel("Percentage (%)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "annual_sentiment_trends.png",
    dpi=300
)

plt.close()

# 7. Repartition mensuelle

monthly = df.groupby("month").size()

plt.figure(figsize=(10, 5))

monthly.plot(
    kind="bar",
    color="#C8692A"
)

plt.title("Distribution of Reviews by Month")
plt.xlabel("Month")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_review_distribution.png",
    dpi=300
)

plt.close()

# 8. Comparaison des sources par annee

source_trends = pd.crosstab(
    df["year"],
    df["source_dataset"]
)

source_trends.to_csv(
    OUTPUT_DIR / "annual_source_statistics.csv"
)

# 9. Export JSON pour le dashboard

time_series_data = {
    "annual_statistics": json.loads(
        annual.reset_index().to_json(
            orient="records"
        )
    ),
    "sentiment_trends": json.loads(
        sentiment_trends.reset_index().to_json(
            orient="records"
        )
    ),
    "monthly_reviews": {
        str(int(month)): int(count)
        for month, count in monthly.items()
    },
    "source_trends": json.loads(
        source_trends.reset_index().to_json(
            orient="records"
        )
    )
}

with open(
    OUTPUT_DIR / "time_series_data.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        time_series_data,
        f,
        indent=4
    )

# 10. Resultats

print("\nSENTIMENT TRENDS")
print(sentiment_trends)

print("\nMONTHLY DISTRIBUTION")
print(monthly)

print("\nREVIEWS BY SOURCE")
print(source_trends)

print("\nTime Series Analysis completed successfully!")
