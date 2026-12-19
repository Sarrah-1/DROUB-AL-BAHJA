# DROUB AL BAHJA

Assistant touristique intelligent pour la ville de Marrakech,
developpe dans le cadre d'un projet universitaire.
Ancien nom du projet : ORKECH.

## Fonctionnalites

- Chatbot touristique multilingue avec RAG et streaming.
- Recommandation personnalisee selon les preferences et le budget.
- Fair Price Radar : comparaison des prix proposes.
- Analyse de sentiment des avis touristiques.
- Analyse statistique et temporelle des donnees.
- Interface touristique interactive.

## Architecture

Le projet utilise une architecture monolithique modulaire :

- Frontend : HTML, CSS et JavaScript.
- Backend : FastAPI et Python.
- Intelligence artificielle : PyTorch et Transformers.
- Chatbot : Llama 3.2 3B via Ollama.
- Recherche semantique : Sentence Transformers.
- Analyse de sentiment : DistilBERT fine-tune.
- Stockage des donnees : CSV et JSON.

## Structure du projet

```text
ORKECH/
├── backend/        API FastAPI
├── frontend/       Interface finale et ressources
├── src/            Moteurs et algorithmes
├── data/           Donnees brutes et traitees
├── models/         Modeles entraines
├── notebooks/      Entrainement des modeles
├── outputs/        Resultats et metriques
├── references/     Prototype historique
├── docs/           Documentation
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Prerequis : Python 3.12 et Ollama.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
```

## Lancement

Demarrer Ollama, puis lancer le backend :

```powershell
python -m uvicorn backend.main:app --port 8000
```

Interface : http://127.0.0.1:8000/app

Documentation API : http://127.0.0.1:8000/docs

## Chatbot RAG

- Base de connaissances : 59 documents.
- Embeddings multilingues : MiniLM, 384 dimensions.
- Recherche par similarite cosinus.
- Recuperation des 3 documents les plus pertinents.
- Generation locale avec Llama 3.2 3B.
- Streaming et affichage des sources.

## Donnees et reproductibilite

Les modeles volumineux et certains jeux de donnees sont exclus
du depot Git. Ils doivent etre recuperes separement.

Le modele DistilBERT complet est necessaire pour l'API de sentiment.
Les donnees d'entrainement sont necessaires pour reproduire les experiences.
Les donnees brutes sont a restaurer dans data/raw/.

Les prix sont indicatifs et proviennent du catalogue du prototype.
Certaines associations entre avis et lieux sont synthetiques et
ne permettent pas une analyse fiable par lieu touristique.


La redistribution des donnees et des ressources doit respecter
leurs droits d'utilisation.

## Statut

<img width="949" height="437" alt="image" src="https://github.com/user-attachments/assets/244fbfa8-4d58-4086-a68c-5284bb9df1f0" />

<img width="941" height="425" alt="image" src="https://github.com/user-attachments/assets/177f5ef9-0497-4d3f-a84c-e56a9742e172" />

<img width="536" height="407" alt="image" src="https://github.com/user-attachments/assets/83734916-8d42-4250-b4db-ce615c1cdad7" />

<img width="266" height="336" alt="image" src="https://github.com/user-attachments/assets/9cfb1242-8912-4717-8f25-e6d183fbfbbd" />
