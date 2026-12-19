from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import json
import sys

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

sys.path.insert(0, str(BASE_DIR / "src"))

app = FastAPI(
    title="ORKECH API",
    description="Intelligent Tourism Assistant for Marrakech",
    version="1.0.0"
)

# ==========================================
# 2. MODELES DE REQUETES
# ==========================================

class RecommendationRequest(BaseModel):

    preferences: str = Field(
        min_length=1,
        max_length=1000
    )

    budget: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    top_n: int = Field(
        default=5,
        ge=1,
        le=29
    )


class FairPriceRequest(BaseModel):

    service: str

    offered_price: float = Field(
        ge=0,
        allow_inf_nan=False
    )


# ==========================================
# 3. PAGE PRINCIPALE
# ==========================================

@app.get("/")
def home():

    return {
        "project": "ORKECH",
        "message": "Welcome to ORKECH API",
        "version": "1.0.0",
        "status": "running"
    }


# ==========================================
# 4. HEALTH CHECK
# ==========================================

@app.get("/api/health")
def health():

    return {
        "status": "healthy",
        "backend": "FastAPI",
        "project": "ORKECH"
    }


# ==========================================
# 5. LECTURE DES FICHIERS JSON
# ==========================================

def load_json(filename):

    path = OUTPUT_DIR / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"File not found: {filename}"
        )

    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


# ==========================================
# 6. DASHBOARD
# ==========================================

@app.get("/api/dashboard")
def dashboard():

    return load_json("dashboard_data.json")


# ==========================================
# 7. TIME SERIES ANALYSIS
# ==========================================

@app.get("/api/time-series")
def time_series():

    return load_json("time_series_data.json")


# ==========================================
# 8. RECOMMENDATION SYSTEM
# ==========================================

@app.post("/api/recommend")
def recommend(request: RecommendationRequest):

    from recommendation_engine_v3 import (
        recommend_with_budget
    )

    if not request.preferences.strip():
        raise HTTPException(
            status_code=422,
            detail="Preferences cannot be empty"
        )

    results = recommend_with_budget(
        preferences=request.preferences,
        budget=request.budget,
        top_n=request.top_n
    )

    recommendations = json.loads(
        results.to_json(
            orient="records",
            force_ascii=False
        )
    )

    return {
        "preferences": request.preferences,
        "budget": request.budget,
        "currency": "MAD",
        "total_results": len(recommendations),
        "recommendations": recommendations,
        "note": "Prices are indicative per offer."
    }


# ==========================================
# 9. FAIR PRICE - LISTE DES SERVICES
# ==========================================

@app.get("/api/fair-price/services")
def fair_price_services():

    from fair_price_engine import prices

    return {
        "total_services": len(prices),
        "services": prices["service"].tolist()
    }


# ==========================================
# 10. FAIR PRICE RADAR
# ==========================================

@app.post("/api/fair-price")
def fair_price(request: FairPriceRequest):

    from fair_price_engine import evaluate_price

    result = evaluate_price(
        request.service,
        request.offered_price
    )

    if result["verdict"] == "Unknown service":
        raise HTTPException(
            status_code=404,
            detail="Service not found"
        )

    return result

# ==========================================
# 11. CHATBOT RAG
# ==========================================

class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )


@app.post("/api/chat")
def chat(request: ChatRequest):

    import requests

    from chatbot_engine import ask_orkech

    if not request.question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty"
        )

    try:

        result = ask_orkech(
            request.question
        )

        return {
            "model": "llama3.2:3b",
            "architecture": "RAG",
            "question": result["question"],
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except requests.exceptions.ConnectionError:

        raise HTTPException(
            status_code=503,
            detail="Ollama is not running"
        )

    except requests.exceptions.Timeout:

        raise HTTPException(
            status_code=504,
            detail="LLM generation timeout"
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Chatbot processing error"
        )
# ==========================================
# 11.2. CHATBOT RAG - STREAMING
# ==========================================

@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty"
        )

    def event_stream():

        import requests

        try:

            from chatbot_engine import stream_orkech

            for event in stream_orkech(request.question):

                yield json.dumps(
                    event,
                    ensure_ascii=False
                ) + "\n"

        except requests.exceptions.Timeout:

            yield json.dumps({
                "type": "error",
                "message": "LLM generation timeout"
            }) + "\n"

        except requests.exceptions.ConnectionError:

            yield json.dumps({
                "type": "error",
                "message": "Ollama connection interrupted"
            }) + "\n"

        except Exception as error:

            print("Streaming error:", error)

            yield json.dumps({
                "type": "error",
                "message": "Chatbot processing error"
            }) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )
# ==========================================
# 12. SENTIMENT ANALYSIS
# ==========================================

class SentimentRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=5000
    )


@app.post("/api/sentiment")
def sentiment(request: SentimentRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=422,
            detail="Review cannot be empty"
        )

    try:

        from sentiment_engine import predict_sentiment

        result = predict_sentiment(request.text)

        return {
            "model": "DistilBERT",
            "training": "Full Fine-tuning",
            "text": result["text"],
            "sentiment": result["sentiment"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"]
        }

    except Exception as error:

        print("Sentiment analysis error:", error)

        raise HTTPException(
            status_code=500,
            detail="Sentiment analysis processing error"
        )

# ==========================================
# 13. FRONTEND ORKECH
# ==========================================

from fastapi.responses import FileResponse

FRONTEND_DIR = BASE_DIR / "frontend"

app.mount(
    "/assets",
    StaticFiles(directory=FRONTEND_DIR / "assets"),
    name="frontend-assets"
)

@app.get("/app", include_in_schema=False)
def orkech_application():

    html_file = FRONTEND_DIR / "orkech_app.html"

    if not html_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Frontend file not found"
        )

    return FileResponse(
        html_file,
        media_type="text/html"
    )
