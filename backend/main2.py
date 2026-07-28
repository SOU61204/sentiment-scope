from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn.functional as F

from model2 import load_model


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow React frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

tokenizer, model = load_model()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)

class TextInput(BaseModel):
    text: str


@app.get("/")
def read_root():

    return {"message": "RoBERTa Sentiment API Running"}


@app.post("/predict")
def predict(data: TextInput):

    inputs = tokenizer(
        data.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():

        outputs = model(**inputs)

        probs = F.softmax(outputs.logits, dim=1)

    confidence = torch.max(probs).item()

    prediction = torch.argmax(probs).item()

    sentiment = "Positive" if prediction == 1 else "Negative"

    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 4)
    }


























# from fastapi import FastAPI
# from pydantic import BaseModel
# import torch
# import torch.nn.functional as F
# from model2 import load_model

# app = FastAPI()

# tokenizer, model = load_model()
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# class TextInput(BaseModel):
#     text: str

# @app.get("/")
# def read_root():
#     return {"message": "RoBERTa Sentiment API Running"}

# @app.post("/predict")
# def predict(data: TextInput):

#     inputs = tokenizer(
#         data.text,
#         return_tensors="pt",
#         truncation=True,
#         padding=True,
#         max_length=128
#     )

#     inputs = {k: v.to(device) for k, v in inputs.items()}

#     with torch.no_grad():
#         outputs = model(**inputs)
#         probs = F.softmax(outputs.logits, dim=1)

#     confidence = torch.max(probs).item()
#     prediction = torch.argmax(probs).item()

#     sentiment = "Positive" if prediction == 1 else "Negative"

#     return {
#         "sentiment": sentiment,
#         "confidence": round(confidence, 4)
#     }









