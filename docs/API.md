# TruthShield AI — API Documentation

## Base URL
```
http://localhost:8000
```

## Endpoints

### GET `/`
Health check.

### GET `/health`
Returns model status.

### POST `/detect`
Single article detection.

**Body:**
```json
{
  "text": "string (required, min 20 chars)",
  "language": "auto | english | sinhala | tamil",
  "source_url": "string (optional)"
}
```

**Response codes:**
- 200: Success
- 400: Text too short / invalid input
- 500: Server error

### POST `/batch-detect`
Analyze up to 10 articles.

**Body:**
```json
[
  {"text": "Article 1..."},
  {"text": "Article 2..."}
]
```

### GET `/stats`
Global detection statistics.

## Verdict Levels

| Verdict | Meaning | Confidence |
|---|---|---|
| FAKE | High probability of misinformation | ≥ 75% |
| LIKELY FAKE | Suspicious content | 55–74% |
| UNCERTAIN | Mixed signals | 40–54% |
| LIKELY REAL | Probably credible | 20–39% |
| REAL | High credibility | < 20% |
