
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models" / "orkech_full_model"

DEVICE = torch.device("cpu")

# ==========================================
# 2. CHARGEMENT DU MODELE ENTRAINE
# ==========================================

print("Loading ORKECH DistilBERT model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

model.to(DEVICE)
model.eval()

print("Sentiment model loaded successfully!")

# Correspondance des classes utilisees pendant
# notre entrainement

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

# ==========================================
# 3. FONCTION DE PREDICTION
# ==========================================

def predict_sentiment(text):

    if not text.strip():
        raise ValueError("Review cannot be empty")

    # Tokenisation du commentaire
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    inputs.pop("token_type_ids", None)

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Prediction sans entrainement
    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    predicted_class = int(
        torch.argmax(probabilities).item()
    )

    # Construction du resultat
    return {
        "text": text,
        "sentiment": LABELS[predicted_class],
        "confidence": round(
            float(probabilities[predicted_class]), 4
        ),
        "probabilities": {
            LABELS[i]: round(
                float(probabilities[i]), 4
            )
            for i in range(3)
        }
    }

# ==========================================
# 4. TEST INTERACTIF
# ==========================================

if __name__ == "__main__":

    print("\nORKECH - SENTIMENT ANALYSIS")
    print("Model: DistilBERT Full Fine-tuning")
    print("=" * 60)

    while True:

        text = input("\nEnter a tourist review: ").strip()

        if text.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not text:
            continue

        result = predict_sentiment(text)

        print("\nSentiment :", result["sentiment"])

        print(
            "Confidence :",
            round(result["confidence"] * 100, 2),
            "%"
        )

        print("\nClass probabilities:")

        for label, probability in result[
            "probabilities"
        ].items():

            print(
                label,
                ":",
                round(probability * 100, 2),
                "%"
            )
