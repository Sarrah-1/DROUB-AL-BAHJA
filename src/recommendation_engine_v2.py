
import pandas as pd
import re
import unicodedata
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent

places = pd.read_csv(
    BASE_DIR / "data" / "processed" / "places.csv"
)

# 1. Garder les attractions et activites

places = places[
    places["category"].isin([
        "things-to-do",
        "day-trips",
        "activities",
        "restaurants"
    ])
].copy().reset_index(drop=True)

# 2. Enrichissement avec des tags thematiques

tags = {
    "jemaa-el-fna": "culture food shopping",
    "koutoubia-mosque": "culture",
    "bahia-palace": "culture",
    "saadian-tombs": "culture",
    "ben-youssef-madrasa": "culture",
    "el-badi-palace": "culture",
    "bab-agnaou": "culture",
    "majorelle-garden": "nature relaxation",
    "yves-saint-laurent-museum": "culture",
    "le-jardin-secret": "nature relaxation culture",
    "menara-gardens": "nature relaxation",
    "maison-de-la-photographie": "culture",
    "dar-el-bacha": "culture food",
    "souks-of-marrakech": "shopping culture",
    "mellah-jewish-quarter": "culture shopping",
    "palmeraie": "nature adventure relaxation",
    "ourika-valley": "nature adventure",
    "atlas-mountains-imlil": "nature adventure",
    "ouzoud-waterfalls": "nature adventure",
    "essaouira": "nature culture",
    "casablanca-day-trip": "culture",
    "agafay-desert": "adventure nature food",
    "sahara-desert-trip": "adventure nature",
    "ait-benhaddou": "culture",
    "ouarzazate": "culture",
    "horseback-riding": "adventure nature",
    "hammam-experience": "relaxation",
    "street-food-tour": "food culture",
    "hot-air-balloon": "adventure nature"
}

places["tags"] = places["place_id"].map(tags).fillna("")

# 3. Creer le contenu de chaque fiche

places["content"] = (
    places["place_name"].fillna("") + " " +
    places["place_name_fr"].fillna("") + " " +
    places["description"].fillna("") + " " +
    places["tags"]
)

# 4. Dictionnaire multilingue des preferences

keywords = {
    "nature": [
        "nature", "garden", "gardens",
        "jardin", "jardins", "landscape",
        "paysage", "طبيعة", "الطبيعة",
        "الحدائق", "حدائق", "المناظر"
    ],
    "culture": [
        "culture", "history", "historical",
        "museum", "museums", "palace",
        "palaces", "architecture",
        "histoire", "historique", "historiques",
        "monuments", "palais", "musee",
        "تاريخ", "ثقافة", "متاحف"
    ],
    "adventure": [
        "adventure", "mountains", "hiking",
        "outdoor", "aventure", "montagne",
        "randonnee", "مغامرة", "جبال"
    ],
    "food": [
        "food", "cuisine", "gastronomy",
        "restaurant", "gastronomie", "repas",
        "nourriture", "طعام", "اكل", "مطاعم"
    ],
    "relaxation": [
        "relaxation", "relaxing", "peaceful",
        "calm", "hammam", "spa", "detente",
        "calme", "استرخاء", "حمام", "راحة"
    ],
    "shopping": [
        "shopping", "market", "markets",
        "handicrafts", "souks", "artisanat",
        "marche", "تسوق", "اسواق"
    ]
}

def normalize(text):
    return "".join(
        c for c in unicodedata.normalize(
            "NFKD", text.lower()
        )
        if not unicodedata.combining(c)
    )

def detect_interests(text):

    text = normalize(text)
    interests = []

    for interest, words in keywords.items():
        if any(
            re.search(
                r"\b" + re.escape(normalize(word)) + r"\b",
                text
            )
            for word in words
        ):
            interests.append(interest)

    return interests

# 5. Charger MiniLM

print("Chargement du Sentence Transformer...")

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    device="cpu"
)

place_embeddings = model.encode(
    places["content"].tolist(),
    normalize_embeddings=True
)

print("Nombre de fiches exploitables :", len(places))
print("Embeddings :", place_embeddings.shape)

# 6. Fonction de recommandation amelioree

def recommend(preferences, top_n=5):

    if not preferences.strip():
        raise ValueError("Preferences vides")

    interests = detect_interests(preferences)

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

    def interest_matching(place_tags):

        if not interests:
            return 0.0

        place_interests = set(place_tags.split())

        return len(
            set(interests) & place_interests
        ) / len(interests)

    results["interest_score"] = results["tags"].apply(
        interest_matching
    )

    if interests:
        results["final_score"] = (
            0.70 * results["similarity_score"]
            + 0.30 * results["interest_score"]
        )
    else:
        results["final_score"] = results["similarity_score"]

    return results.sort_values(
        "final_score",
        ascending=False
    ).head(top_n)[[
        "place_name",
        "category",
        "description",
        "tags",
        "similarity_score",
        "interest_score",
        "final_score"
    ]]

# 7. Test manuel

if __name__ == "__main__":

    preferences = input(
        "\nEnter your travel preferences: "
    )

    print("\nDetected interests :",
          detect_interests(preferences))

    results = recommend(preferences)

    print("\nTOP 5 RECOMMENDATIONS - V2")
    print("=" * 60)

    print(results[[
        "place_name",
        "tags",
        "similarity_score",
        "interest_score",
        "final_score"
    ]].to_string(index=False))
