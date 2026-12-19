
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Charger les vrais commentaires et notes
df = pd.read_csv(DATA_DIR / "reviews_cleaned.csv")

df = df[["review_text", "rating"]].copy()

# Creation des labels
def get_label(rating):
    if rating <= 2:
        return 0
    elif rating == 3:
        return 1
    else:
        return 2

df["label"] = df["rating"].apply(get_label)

# Eviter les doublons entre train et test
df["text_key"] = (
    df["review_text"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Exclure les textes identiques ayant des labels differents
conflicts = df.groupby("text_key")["label"].nunique()
conflicts = conflicts[conflicts > 1].index

print("Textes avec labels contradictoires :", len(conflicts))

df = df[~df["text_key"].isin(conflicts)]
df = df.drop_duplicates(subset=["text_key"])

df = df[["review_text", "label"]]

# Separation 80% train et 20% temporaire
train, temp = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

# Separation 10% validation et 10% test
validation, test = train_test_split(
    temp,
    test_size=0.50,
    random_state=42,
    stratify=temp["label"]
)

# Sauvegarde des datasets
train.to_csv(DATA_DIR / "train.csv", index=False)
validation.to_csv(DATA_DIR / "validation.csv", index=False)
test.to_csv(DATA_DIR / "test.csv", index=False)

# Resultats
print("\nNombre total d'avis retenus :", len(df))
print("Training Set :", len(train))
print("Validation Set :", len(validation))
print("Test Set :", len(test))

print("\nDistribution des labels - Training :")
print(train["label"].value_counts())

print("\nDistribution des labels - Validation :")
print(validation["label"].value_counts())

print("\nDistribution des labels - Test :")
print(test["label"].value_counts())

print("\nPreparation terminee avec succes !")
