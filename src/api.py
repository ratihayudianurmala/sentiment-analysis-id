from fastapi import FastAPI
from pydantic import BaseModel
import pickle

# load model dan vectorizer
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

app = FastAPI()

class InputText(BaseModel):
    text: str

@app.get("/")
def root():
    return {"message": "Sentiment Analysis API is running!"}

@app.post("/predict")
def predict(input: InputText):
    vec = vectorizer.transform([input.text])
    prediction = model.predict(vec)[0]
    probability = model.predict_proba(vec).max()
    
    return {
        "text": input.text,
        "sentiment": prediction,
        "confidence": round(float(probability), 4)
    }