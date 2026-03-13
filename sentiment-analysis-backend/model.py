import os
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification

# Device auto-detect
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Absolute path (VERY IMPORTANT)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "roberta_sentiment_100k")

def load_model():
    tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
    model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)

    model.to(device)
    model.eval()

    return tokenizer, model












# import torch
# from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# MODEL_PATH = "saved_model"
# device = torch.device("cuda")

# def load_model():
#     tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH)
#     model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
#     model.to(device)
#     model.eval()
#     return tokenizer, model