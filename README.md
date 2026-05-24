# Sentiment Analysis API

End-to-end NLP project untuk klasifikasi sentimen komentar positif atau negatif menggunakan Machine Learning.

## Tech Stack
- Python, Scikit-learn, TF-IDF
- MLflow (experiment tracking)
- FastAPI (model serving)
- Docker (containerization)

## Project Structure

    sentiment-analysis-id/
    ├── data/           # dataset (tidak di-push ke GitHub)
    ├── models/         # trained models
    ├── src/
    │   ├── load_data.py    # ambil dataset via HuggingFace API
    │   ├── train.py        # training + MLflow tracking
    │   ├── save_model.py   # simpan model terbaik
    │   └── api.py          # FastAPI serving
    ├── Dockerfile
    └── requirements-docker.txt

## How to Run

### Local
```bash
pip install -r requirements-docker.txt
uvicorn src.api:app --reload
```

### Docker
```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

## API Endpoint

`POST /predict`
```json
{
  "text": "This movie was absolutely amazing!"
}
```

Response:
```json
{
  "text": "This movie was absolutely amazing!",
  "sentiment": "positive",
  "confidence": 0.6575
}
```

## MLflow Experiment Results

| Run | max_features | C | Accuracy | F1 Score |
|-----|-------------|---|----------|----------|
| Run 1 (best) | 5000 | 1.0 | 0.8833 | 0.8772 |
| Run 2 | 3000 | 0.5 | 0.8333 | 0.8305 |
