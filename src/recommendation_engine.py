
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. Chargement du catalogue touristique
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

places = pd.read_csv(DATA_DIR / "places.csv")

# Garder les lieux avec une description
places = places[
    places["description"].fillna("").str.strip().ne("")
].copy()

# Exclure les guides pratiques et les fiches generiques
places = places[
    places["category"].isin([
        "things-to-do",
        "day-trips",
        "activities",
        "restaurants"
    ])
].reset_index(drop=True)

print("Nombre de lieux exploitables :", len(places))

# ==========================================
# 2. Preparation des caracteristiques
# ==========================================

places["content"] = (
    places["place_name"].fillna("") + " " +
    places["place_name_fr"].fillna("") + " " +
    places["category"].fillna("") + " " +
    places["description"].fillna("")
)

# ==========================================
# 3. Chargement du Transformer
# ==========================================

print("\nChargement du Sentence Transformer...")

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

print("Modele charge avec succes !")

# ==========================================
# 4. Creation des embeddings
# ==========================================

place_embeddings = model.encode(
    places["content"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Dimensions des embeddings :",
      place_embeddings.shape)

# ==========================================
# 5. Fonction de recommandation
# ==========================================

def recommend(preferences, top_n=5):

    if not preferences.strip():
        raise ValueError("Preferences vides")

    user_embedding = model.encode(
        [preferences],
        normalize_embeddings=True
    )

    scores = cosine_similarity(
        user_embedding,
        place_embeddings
    )[0]

    results = places.copy()
    results["similarity_score"] = scores

    results = results.sort_values(
        by="similarity_score",
        ascending=False
    )

    return results.head(top_n)[[
        "place_name",
        "category",
        "description",
        "similarity_score"
    ]]

# ==========================================
# 6. Test du moteur
# ==========================================

if __name__ == "__main__":

    preferences = input(
        "\nEnter your travel preferences: "
    )

    recommendations = recommend(preferences)

    print("\nTOP 5 RECOMMENDATIONS")
    print("=" * 60)

    for i, (_, row) in enumerate(
        recommendations.iterrows(), start=1
    ):
        print(f"\n{i}. {row['place_name']}")
        print("Category :", row["category"])
        print("Description :", row["description"])
        print(
            "Similarity :",
            round(row["similarity_score"], 4)
        )
        print("-" * 60)
