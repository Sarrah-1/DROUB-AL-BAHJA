
import pandas as pd
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# 1. Charger les donnees touristiques

places = pd.read_csv(
    DATA_DIR / "places.csv"
).fillna("")

prices = pd.read_csv(
    DATA_DIR / "fair_prices.csv"
).fillna("")

documents = []

# 2. Construire les documents touristiques

for _, row in places.iterrows():

    content = (
        f"Place: {row['place_name']}\n"
        f"French name: {row['place_name_fr']}\n"
        f"Category: {row['category']}\n"
        f"Description: {row['description']}\n"
        f"Distance: {row['distance']}\n"
        f"Duration: {row['duration']}\n"
        f"Indicative prices in MAD: "
        f"{row['price_details']}\n"
        f"Source: ORKECH prototype"
    )

    documents.append({
        "title": row["place_name"],
        "type": "tourist_place",
        "content": content
    })

# 3. Ajouter les references tarifaires

for _, row in prices.iterrows():

    content = (
        f"Service: {row['service']}\n"
        f"Reference minimum price: "
        f"{row['min_price']} MAD\n"
        f"Reference maximum price: "
        f"{row['max_price']} MAD\n"
        f"Notes: {row['notes']}\n"
        f"Source: ORKECH price catalogue"
    )

    documents.append({
        "title": row["service"],
        "type": "price_reference",
        "content": content
    })

# 4. Sauvegarder la base de connaissances

with open(
    DATA_DIR / "knowledge_base.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        documents,
        f,
        indent=4,
        ensure_ascii=False
    )

print("Knowledge Base created successfully!")
print("Total documents :", len(documents))

# 5. Charger le Sentence Transformer

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    device="cpu"
)

# 6. Transformer les documents en vecteurs

document_embeddings = model.encode(
    [doc["content"] for doc in documents],
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Embeddings :", document_embeddings.shape)

# 7. Fonction de recherche semantique

def retrieve(question, top_k=3):

    if not question.strip():
        raise ValueError("Question vide")

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in indices:

        results.append({
            "title": documents[index]["title"],
            "content": documents[index]["content"],
            "score": float(scores[index])
        })

    return results

# 8. Test du Retrieval

if __name__ == "__main__":

    question = input("\nAsk ORKECH a question: ")

    results = retrieve(question)

    print("\nRETRIEVED DOCUMENTS")
    print("=" * 60)

    for i, result in enumerate(results, start=1):

        print(f"\nDocument {i}")
        print("Title :", result["title"])
        print("Score :", round(result["score"], 4))
        print(result["content"])
        print("-" * 60)
