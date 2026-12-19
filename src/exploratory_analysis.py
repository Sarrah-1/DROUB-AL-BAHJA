
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Chargement des datasets
reviews = pd.read_csv(DATA_DIR / "reviews_enriched.csv")
prices = pd.read_csv(DATA_DIR / "prices_cleaned.csv")

sns.set_theme(style="whitegrid")

# ========================================
# 1. Statistiques generales
# ========================================

print("STATISTIQUES GENERALES")
print("Nombre d'avis :", len(reviews))
print("Note moyenne :", round(reviews["rating"].mean(), 2))
print("Nombre de prix :", len(prices))

# ========================================
# 2. Distribution des notes
# ========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=reviews,
    x="rating",
    color="#C8692A"
)

plt.title("Distribution of Tourist Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "rating_distribution.png", dpi=300)
plt.close()

# ========================================
# 3. Sentiments bases sur les notes
# ========================================

def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

reviews["sentiment"] = reviews["rating"].apply(get_sentiment)

sentiments = reviews["sentiment"].value_counts()

print("\nDistribution des sentiments :")
print(sentiments)

print("\nPourcentages :")
print(reviews["sentiment"].value_counts(normalize=True) * 100)

plt.figure(figsize=(7, 7))

plt.pie(
    sentiments,
    labels=sentiments.index,
    autopct="%1.1f%%",
    colors=["#2F7F7A", "#E8B44F", "#C95D50"],
    startangle=90
)

plt.title("Rating-Based Sentiment Distribution")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sentiment_distribution.png", dpi=300)
plt.close()

# ========================================
# 4. Evolution des avis par annee
# ========================================

reviews["review_date"] = pd.to_datetime(
    reviews["review_date"],
    errors="coerce"
)

reviews["year"] = reviews["review_date"].dt.year

annual_reviews = reviews.groupby("year").size()

plt.figure(figsize=(11, 5))

annual_reviews.plot(
    marker="o",
    color="#C8692A"
)

plt.title("Evolution of Reviews Over Time")
plt.xlabel("Year")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "reviews_evolution.png", dpi=300)
plt.close()

# ========================================
# 5. Longueur des commentaires
# ========================================

reviews["word_count"] = reviews["review_text"].str.split().str.len()

print("\nLongueur moyenne des commentaires :")
print(round(reviews["word_count"].mean(), 2), "mots")

plt.figure(figsize=(9, 5))

sns.histplot(
    reviews["word_count"],
    bins=50,
    color="#2F7F7A"
)

plt.title("Review Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "review_length.png", dpi=300)
plt.close()

# ========================================
# 6. Analyse des prix
# ========================================

print("\nCategories disponibles :")
print(prices["category"].value_counts())

print("\nStatistiques des prix par categorie :")

price_stats = prices.groupby("category")["price"].agg(
    ["count", "min", "max", "mean", "median"]
).round(2)

print(price_stats)

price_stats.to_csv(
    OUTPUT_DIR / "price_statistics.csv"
)

print("\nAnalyse exploratoire terminee avec succes !")
print("Resultats disponibles dans le dossier outputs.")
