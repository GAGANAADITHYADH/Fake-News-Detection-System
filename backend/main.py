from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn
import re
import time
from detector import FakeNewsDetector

app = FastAPI(
    title="AI Fake News Detection API",
    description="Multilingual fake news detection for Sri Lanka and beyond",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = FakeNewsDetector()

class NewsInput(BaseModel):
    text: str
    language: Optional[str] = "auto"
    source_url: Optional[str] = None

class DetectionResult(BaseModel):
    verdict: str
    confidence: float
    label: str
    language_detected: str
    explanation: str
    red_flags: list
    credibility_score: int
    processing_time: float

@app.get("/")
def root():
    return {"message": "Fake News Detection API is running", "version": "1.0.0"}

@app.get("/health")
def health():
    return {"status": "healthy", "model": "loaded"}

@app.post("/detect", response_model=DetectionResult)
def detect_fake_news(news: NewsInput):
    if len(news.text.strip()) < 20:
        raise HTTPException(status_code=400, detail="Text too short. Please provide at least 20 characters.")
    
    start = time.time()
    result = detector.analyze(news.text, news.language)
    result["processing_time"] = round(time.time() - start, 3)
    return result

@app.post("/batch-detect")
def batch_detect(items: list[NewsInput]):
    if len(items) > 10:
        raise HTTPException(status_code=400, detail="Max 10 items per batch")
    results = []
    for item in items:
        r = detector.analyze(item.text, item.language)
        r["processing_time"] = 0
        results.append(r)
    return {"results": results, "total": len(results)}

@app.get("/stats")
def get_stats():
    return {
        "total_analyzed": detector.total_analyzed,
        "fake_detected": detector.fake_detected,
        "real_detected": detector.real_detected,
        "languages_supported": ["English", "Sinhala", "Tamil", "Auto-detect"]
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
