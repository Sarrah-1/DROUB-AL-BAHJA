
from recommendation_engine import recommend
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

profiles = {
    "Nature": "I love nature, peaceful gardens and beautiful landscapes.",

    "Culture": "I enjoy history, museums, palaces and traditional architecture.",

    "Adventure": "I love adventure, mountains, hiking and outdoor activities.",

    "Food": "I want to discover Moroccan traditional food and local cuisine.",

    "Relaxation": "I want relaxing activities, hammam and peaceful places.",

    "Shopping": "I enjoy traditional markets, handicrafts and shopping.",

    "French": "Je souhaite visiter des monuments historiques et des palais.",

    "Arabic": "أحب الطبيعة والحدائق والمناظر الجميلة"
}

all_results = []

for profile, preferences in profiles.items():

    print("\n" + "=" * 60)
    print("PROFILE :", profile)
    print("Preferences :", preferences)
    print("=" * 60)

    results = recommend(preferences, top_n=5)

    for rank, (_, row) in enumerate(
        results.iterrows(), start=1
    ):
        print(
            rank,
            row["place_name"],
            "| Similarity :",
            round(row["similarity_score"], 4)
        )

        all_results.append({
            "profile": profile,
            "preferences": preferences,
            "rank": rank,
            "place_name": row["place_name"],
            "similarity_score": row["similarity_score"]
        })

df = pd.DataFrame(all_results)

df.to_csv(
    BASE_DIR / "outputs" / "recommendation_tests.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nTous les tests sont termines !")
print("Resultats sauvegardes dans outputs.")
