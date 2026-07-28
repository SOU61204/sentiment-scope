import os
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "roberta_sentiment_best")


def load_model():

    if not os.path.exists(MODEL_PATH):
        raise Exception(f"Model folder not found: {MODEL_PATH}")

    tokenizer = RobertaTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = RobertaForSequenceClassification.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model.to(device)
    model.eval()

    return tokenizer, model