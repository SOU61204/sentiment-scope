import os
import random
import pandas as pd
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    Trainer,
    TrainingArguments
)

from torch.utils.data import Dataset


# =========================
# DEVICE
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training on:", device)


# =========================
# LOAD DATA
# =========================

df = pd.read_csv("twitter_dataset2.csv", encoding="latin-1", header=None)
df.columns = ["label", "id", "date", "query", "user", "text"]

df = df.sample(n=300000, random_state=42).reset_index(drop=True)
df["label"] = df["label"].replace(4, 1)


# =========================
# AUGMENTATION LISTS
# =========================

# NEG_PREFIXES = ["not very", "not really", "never truly"]
# NEG_ADJECTIVES = ["good overall", "impressive in practice", "effective in real use"]
# NEG_SUFFIXES = ["at all", "in real usage", "for daily use"]

# CONTRAST_CONNECTORS = ["however", "but", "although"]
# CONTRAST_WEAKNESSES = ["it lacks depth", "it feels incomplete", "it was disappointing"]
# CONTRAST_ENDINGS = ["overall", "in practice", "after testing"]

NEG_PREFIXES = [
    "not very", "not really", "never truly",
    "not particularly", "barely", "hardly",
    "not exactly", "not quite", "not even",
    "far from", "by no means", "scarcely",
    "almost not", "not in the slightest",
    "not at all", "definitely not",
    "not remotely", "not especially"
]

NEG_ADJECTIVES = [
    "good overall",
    "impressive in practice",
    "effective in real use",
    "useful in daily life",
    "reliable in most cases",
    "satisfying to use",
    "worth the effort",
    "pleasant to experience",
    "high quality",
    "well designed",
    "user friendly",
    "efficient in performance",
    "practical for everyday use",
    "strong in execution",
    "consistent in results"
]

NEG_SUFFIXES = [
    "at all",
    "in real usage",
    "for daily use",
    "in practice",
    "when it matters",
    "in actual scenarios",
    "over time",
    "after using it",
    "in real situations",
    "under normal conditions",
    "for regular use",
    "in the long run",
    "on a daily basis",
    "for most people"
]

CONTRAST_CONNECTORS = [
    "however",
    "but",
    "although",
    "yet",
    "still",
    "even so",
    "on the other hand",
    "that said",
    "though",
    "nevertheless",
    "nonetheless",
    "in contrast",
    "at the same time",
    "despite that",
    "regardless"
]

CONTRAST_WEAKNESSES = [
    "it lacks depth",
    "it feels incomplete",
    "it was disappointing",
    "it falls short",
    "it could be better",
    "it misses the mark",
    "it feels underwhelming",
    "it has noticeable flaws",
    "it lacks consistency",
    "it doesn't deliver fully",
    "it feels rushed",
    "it is not very reliable",
    "it struggles to impress",
    "it lacks polish",
    "it feels mediocre"
]

CONTRAST_ENDINGS = [
    "overall",
    "in practice",
    "after testing",
    "in the end",
    "when you look closely",
    "after using it for a while",
    "in real life",
    "in actual use",
    "upon closer inspection",
    "over time",
    "in the long run",
    "at the end of the day",
    "after everything",
    "all things considered",
    "for the most part"
]
# =========================
# AUGMENT FUNCTION
# =========================

def augment(text, label):
    if random.random() < 0.25:
        if label == 1:
            text = f"{random.choice(NEG_PREFIXES)} {random.choice(NEG_ADJECTIVES)} {random.choice(NEG_SUFFIXES)}. {text}"
            label = 0
        else:
            text = f"{text} {random.choice(CONTRAST_CONNECTORS)} {random.choice(CONTRAST_WEAKNESSES)} {random.choice(CONTRAST_ENDINGS)}"
    return text, label


df["text"], df["label"] = zip(*[
    augment(str(t), l) for t, l in zip(df["text"], df["label"])
])


# =========================
# SPLIT
# =========================

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


# =========================
# TOKENIZER
# =========================

tokenizer = RobertaTokenizer.from_pretrained("roberta-base")


# =========================
# DATASET CLASS
# =========================

class TwitterDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }


train_dataset = TwitterDataset(train_texts, train_labels, tokenizer)
val_dataset = TwitterDataset(val_texts, val_labels, tokenizer)


# =========================
# METRICS
# =========================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
        "precision": precision_score(labels, preds, average="weighted"),
        "recall": recall_score(labels, preds, average="weighted")
    }


# =========================
# TRAIN FUNCTION
# =========================

def train_model(lr, batch_size, epochs, warmup, weight_decay, run_name):

    model = RobertaForSequenceClassification.from_pretrained(
        "roberta-base",
        num_labels=2
    )

    training_args = TrainingArguments(
        output_dir=f"./results/{run_name}",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64,
        learning_rate=lr,
        warmup_steps=warmup,
        weight_decay=weight_decay,
        eval_strategy="epoch",   # ✅ FIXED
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=True,
        logging_dir=f"./logs/{run_name}",
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()
    results = trainer.evaluate()

    return results, trainer.model


# =========================
# EXPERIMENTS
# =========================

experiments = [
  (2e-5, 32, 4, 500, 0.01, "best_overall")
]

# experiments = [
   
# (3e-5, 32, 4, 200, 0.01, "balanced")
# ]
# #1  (2e-5, 16, 3, 0, 0.0, "baseline")
#     # 2(3e-5, 16, 3, 0, 0.0, "higher_lr")
#     # (1e-5, 32, 3, 0, 0.0, "lower_lr"),
#     # (2e-5, 32, 5, 100, 0.01, "more_epochs"),
#     # (2e-5, 16, 3, 500, 0.1, "high_decay"),
#     # (3e-5, 32, 4, 200, 0.01, "balanced")
# =========================
# MAIN EXECUTION
# =========================

if __name__ == "__main__":

    all_results = []
    models = {}

    for lr, bs, ep, ws, wd, name in experiments:
        print("\nRunning experiment:", name)

        res, trained_model = train_model(lr, bs, ep, ws, wd, name)

        models[name] = trained_model

        all_results.append({
            "Run": name,
            "Accuracy": round(res["eval_accuracy"], 4),
            "F1": round(res["eval_f1"], 4),
            "Precision": round(res["eval_precision"], 4),
            "Recall": round(res["eval_recall"], 4),
            "Loss": round(res["eval_loss"], 4)
        })

    # RESULTS
    results_df = pd.DataFrame(all_results).sort_values("F1", ascending=False)
    print(results_df)

    results_df.to_csv("comparison_results.csv", index=False)

    # SAVE BEST MODEL
    best_run = results_df.iloc[0]["Run"]
    print("Best experiment:", best_run)

    best_model = models[best_run]

    save_path = "roberta_sentiment_best"
    os.makedirs(save_path, exist_ok=True)

    best_model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    print("Training complete. Model saved to:", save_path)







# import random
# import pandas as pd
# import numpy as np
# import torch

# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# from transformers import (
#     RobertaTokenizer,
#     RobertaForSequenceClassification,
#     Trainer,
#     TrainingArguments
# )

# from torch.utils.data import Dataset


# # =========================
# # DEVICE
# # =========================

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Training on:", device)


# # =========================
# # LOAD DATA
# # =========================

# df = pd.read_csv("twitter_dataset2.csv", encoding="latin-1", header=None)
# df.columns = ["label", "id", "date", "query", "user", "text"]

# df = df.sample(n=300000, random_state=42).reset_index(drop=True)
# df["label"] = df["label"].replace(4, 1)


# # =========================
# # AUGMENTATION LISTS
# # =========================
# # =========================
# # AUGMENTATION LISTS (EXPANDED)
# # =========================

# NEG_PREFIXES = [
#     "not very", "not really", "never truly",
#     "not particularly", "barely", "hardly",
#     "not exactly", "not quite", "not even",
#     "far from", "by no means", "scarcely",
#     "almost not", "not in the slightest",
#     "not at all", "definitely not",
#     "not remotely", "not especially"
# ]

# NEG_ADJECTIVES = [
#     "good overall",
#     "impressive in practice",
#     "effective in real use",
#     "useful in daily life",
#     "reliable in most cases",
#     "satisfying to use",
#     "worth the effort",
#     "pleasant to experience",
#     "high quality",
#     "well designed",
#     "user friendly",
#     "efficient in performance",
#     "practical for everyday use",
#     "strong in execution",
#     "consistent in results"
# ]

# NEG_SUFFIXES = [
#     "at all",
#     "in real usage",
#     "for daily use",
#     "in practice",
#     "when it matters",
#     "in actual scenarios",
#     "over time",
#     "after using it",
#     "in real situations",
#     "under normal conditions",
#     "for regular use",
#     "in the long run",
#     "on a daily basis",
#     "for most people"
# ]

# CONTRAST_CONNECTORS = [
#     "however",
#     "but",
#     "although",
#     "yet",
#     "still",
#     "even so",
#     "on the other hand",
#     "that said",
#     "though",
#     "nevertheless",
#     "nonetheless",
#     "in contrast",
#     "at the same time",
#     "despite that",
#     "regardless"
# ]

# CONTRAST_WEAKNESSES = [
#     "it lacks depth",
#     "it feels incomplete",
#     "it was disappointing",
#     "it falls short",
#     "it could be better",
#     "it misses the mark",
#     "it feels underwhelming",
#     "it has noticeable flaws",
#     "it lacks consistency",
#     "it doesn't deliver fully",
#     "it feels rushed",
#     "it is not very reliable",
#     "it struggles to impress",
#     "it lacks polish",
#     "it feels mediocre"
# ]

# CONTRAST_ENDINGS = [
#     "overall",
#     "in practice",
#     "after testing",
#     "in the end",
#     "when you look closely",
#     "after using it for a while",
#     "in real life",
#     "in actual use",
#     "upon closer inspection",
#     "over time",
#     "in the long run",
#     "at the end of the day",
#     "after everything",
#     "all things considered",
#     "for the most part"
# ]


# # =========================
# # AUGMENT FUNCTION
# # =========================

# def augment(text, label):
#     if random.random() < 0.25:
#         if label == 1:
#             prefix = random.choice(NEG_PREFIXES)
#             adj = random.choice(NEG_ADJECTIVES)
#             suffix = random.choice(NEG_SUFFIXES)
#             text = f"{prefix} {adj} {suffix}. {text}"
#             label = 0
#         else:
#             conn = random.choice(CONTRAST_CONNECTORS)
#             weak = random.choice(CONTRAST_WEAKNESSES)
#             end = random.choice(CONTRAST_ENDINGS)
#             text = f"{text} {conn} {weak} {end}"

#     return text, label


# aug_texts = []
# aug_labels = []

# for t, l in zip(df["text"], df["label"]):
#     new_t, new_l = augment(str(t), l)
#     aug_texts.append(new_t)
#     aug_labels.append(new_l)

# df["text"] = aug_texts
# df["label"] = aug_labels


# # =========================
# # SPLIT
# # =========================

# train_texts, val_texts, train_labels, val_labels = train_test_split(
#     df["text"].tolist(),
#     df["label"].tolist(),
#     test_size=0.2,
#     random_state=42,
#     stratify=df["label"]
# )


# # =========================
# # TOKENIZER
# # =========================

# tokenizer = RobertaTokenizer.from_pretrained("roberta-base")


# # =========================
# # DATASET CLASS
# # =========================

# class TwitterDataset(Dataset):
#     def __init__(self, texts, labels, tokenizer, max_len=256):
#         self.texts = texts
#         self.labels = labels
#         self.tokenizer = tokenizer
#         self.max_len = max_len

#     def __len__(self):
#         return len(self.labels)

#     def __getitem__(self, idx):
#         encoding = self.tokenizer(
#             str(self.texts[idx]),
#             max_length=self.max_len,
#             padding="max_length",
#             truncation=True,
#             return_tensors="pt"
#         )

#         return {
#             "input_ids": encoding["input_ids"].flatten(),
#             "attention_mask": encoding["attention_mask"].flatten(),
#             "labels": torch.tensor(self.labels[idx], dtype=torch.long)
#         }


# train_dataset = TwitterDataset(train_texts, train_labels, tokenizer)
# val_dataset = TwitterDataset(val_texts, val_labels, tokenizer)


# # =========================
# # METRICS
# # =========================

# def compute_metrics(eval_pred):
#     logits, labels = eval_pred
#     preds = np.argmax(logits, axis=-1)

#     return {
#         "accuracy": accuracy_score(labels, preds),
#         "f1": f1_score(labels, preds, average="weighted"),
#         "precision": precision_score(labels, preds, average="weighted"),
#         "recall": recall_score(labels, preds, average="weighted")
#     }


# # =========================
# # TRAIN FUNCTION
# # =========================

# def train_model(lr, batch_size, epochs, warmup, weight_decay, run_name):

#     model = RobertaForSequenceClassification.from_pretrained(
#         "roberta-base",
#         num_labels=2
#     )

#     training_args = TrainingArguments(
#         output_dir=f"./results/{run_name}",
#         num_train_epochs=epochs,
#         per_device_train_batch_size=batch_size,
#         per_device_eval_batch_size=64,
#         learning_rate=lr,
#         warmup_steps=warmup,
#         weight_decay=weight_decay,
#         eval_strategy="epoch",
#         save_strategy="epoch",
#         load_best_model_at_end=True,
#         fp16=True,
#         logging_dir=f"./logs/{run_name}",
#         report_to="none"
#     )

#     trainer = Trainer(
#         model=model,
#         args=training_args,
#         train_dataset=train_dataset,
#         eval_dataset=val_dataset,
#         compute_metrics=compute_metrics
#     )

#     trainer.train()
#     results = trainer.evaluate()

#     return results


# # =========================
# # EXPERIMENTS
# # =========================

# experiments = [
   
# (3e-5, 32, 4, 200, 0.01, "balanced")
# ]
# #1  (2e-5, 16, 3, 0, 0.0, "baseline")
#     # 2(3e-5, 16, 3, 0, 0.0, "higher_lr")
#     # (1e-5, 32, 3, 0, 0.0, "lower_lr"),
#     # (2e-5, 32, 5, 100, 0.01, "more_epochs"),
#     # (2e-5, 16, 3, 500, 0.1, "high_decay"),
#     # (3e-5, 32, 4, 200, 0.01, "balanced")


# # =========================
# # RUN EXPERIMENTS
# # =========================

# all_results = []

# for lr, bs, ep, ws, wd, name in experiments:
#     print("\nRunning experiment:", name)

#     res = train_model(lr, bs, ep, ws, wd, name)

#     all_results.append({
#         "Run": name,
#         "Accuracy": round(res["eval_accuracy"], 4),
#         "F1": round(res["eval_f1"], 4),
#         "Precision": round(res["eval_precision"], 4),
#         "Recall": round(res["eval_recall"], 4),
#         "Loss": round(res["eval_loss"], 4)
#     })


# results_df = pd.DataFrame(all_results)
# results_df = results_df.sort_values("F1", ascending=False)

# print(results_df)

# results_df.to_csv("comparison_results.csv", index=False)


# # =========================
# # SAVE BEST MODEL
# # =========================

# best_run = results_df.iloc[0]["Run"]
# print("Best experiment:", best_run)

# best_model = RobertaForSequenceClassification.from_pretrained(
#     f"./results/{best_run}"
# )

# save_path = "roberta_sentiment_best"

# best_model.save_pretrained(save_path)
# tokenizer.save_pretrained(save_path)

# print("Training complete. Model saved to:", save_path)





