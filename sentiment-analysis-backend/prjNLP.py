import random
import itertools
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

# =========================
# 1. DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_csv("twitter_dataset.csv", encoding="latin-1", header=None)
df.columns = ["label", "id", "date", "query", "user", "text"]

df = df.sample(n=200000, random_state=42).reset_index(drop=True)
df["label"] = df["label"].replace(4, 1)

# =========================
# 3. GENERATE 500 UNIQUE ITEMS PER CATEGORY
# =========================

def generate_unique(base_list, modifier_list, limit=500):
    combos = list(set(
        f"{b} {m}".strip()
        for b in base_list
        for m in modifier_list
    ))
    random.shuffle(combos)
    return combos[:limit]

# ---------- NEGATION PARTS ----------

BASE_NEG = [
    "not","never","hardly","barely","rarely","scarcely",
    "almost never","virtually not","by no means","not exactly",
    "not really","not quite","not particularly","not especially",
    "not remotely","not even","not sufficiently","not adequately",
    "not fully","not strongly","not truly","not genuinely",
    "not convincingly","not properly","not effectively"
]

NEG_INTENSIFIERS = [
    "very","extremely","particularly","especially","remarkably",
    "incredibly","surprisingly","unusually","exceptionally",
    "truly","genuinely","honestly","clearly","obviously",
    "deeply","highly","strongly","greatly","significantly","terribly"
]

NEG_PREFIXES = generate_unique(BASE_NEG, NEG_INTENSIFIERS)

BASE_ADJ = [
    "good","great","impressive","useful","helpful","practical","engaging",
    "exciting","memorable","reliable","convincing","satisfying","pleasant",
    "enjoyable","appealing","valuable","meaningful","effective","efficient",
    "strong","amazing","outstanding","remarkable","solid","fantastic",
    "innovative","creative","dynamic","stable","smooth"
]

ADJ_MOD = [
    "overall","in practice","for daily use","in reality","for most people",
    "under pressure","over time","during testing","in comparison","generally",
    "typically","normally","consistently","frequently","occasionally","rarely"
]

NEG_ADJECTIVES = generate_unique(BASE_ADJ, ADJ_MOD)

SUFFIX_BASE = [
    "at all","in any way","in the slightest","by any standard","in practice",
    "for everyday use","for most people","under normal conditions","as expected",
    "in real usage","overall","in reality","during testing","after prolonged use"
]

SUFFIX_EXT = [
    "today","recently","so far","over time","in comparison","on average",
    "for beginners","for professionals","for casual use","in production",
    "in deployment","during evaluation","in experiments","in benchmarks"
]

NEG_SUFFIXES = generate_unique(SUFFIX_BASE, SUFFIX_EXT)

# ---------- CONTRAST PARTS ----------

BASE_CONN = [
    "but","however","although","even though","yet","still","though",
    "on the other hand","despite that","at the same time"
]

STYLE_CONN = [
    "interestingly","surprisingly","unfortunately","regrettably",
    "oddly","ironically","unexpectedly","sadly","notably","curiously"
]

CONTRAST_CONNECTORS = generate_unique(STYLE_CONN, BASE_CONN)

WEAK_BASE = [
    "it falls short","it lacks depth","it feels incomplete","it could be better",
    "it was disappointing","it wasn’t impressive","it didn’t meet expectations",
    "it felt underwhelming","it lacked consistency","it had noticeable flaws",
    "it wasn’t worth it","it felt average","it lacked impact","it wasn’t engaging"
]

WEAK_MOD = [
    "overall","in practice","during use","over time","in comparison",
    "for the price","in this category","for beginners","for experts",
    "in daily scenarios","in production","under stress","after testing"
]

CONTRAST_WEAKNESSES = generate_unique(WEAK_BASE, WEAK_MOD)

END_BASE = [
    "overall","in the end","after extended use","in daily use","over time",
    "in the long run","when tested properly","under pressure","in comparison",
    "for the price","for its category","considering expectations"
]

END_MOD = [
    "for most users","for professionals","for beginners","in production",
    "in real scenarios","in benchmarks","in evaluation","in experiments",
    "during testing","in deployment","after updates","across versions"
]

CONTRAST_ENDINGS = generate_unique(END_BASE, END_MOD)

print("Generated:")
print(len(NEG_PREFIXES), "NEG_PREFIXES")
print(len(NEG_ADJECTIVES), "NEG_ADJECTIVES")
print(len(NEG_SUFFIXES), "NEG_SUFFIXES")
print(len(CONTRAST_CONNECTORS), "CONTRAST_CONNECTORS")
print(len(CONTRAST_WEAKNESSES), "CONTRAST_WEAKNESSES")
print(len(CONTRAST_ENDINGS), "CONTRAST_ENDINGS")

# =========================
# 4. AUGMENTATION
# =========================

def augment(text, label):
    if random.random() < 0.25:

        if label == 1:
            prefix = random.choice(NEG_PREFIXES)
            adj = random.choice(NEG_ADJECTIVES)
            suffix = random.choice(NEG_SUFFIXES)

            text = f"{prefix} {adj} {suffix}. {text}"
            label = 0

        else:
            conn = random.choice(CONTRAST_CONNECTORS)
            weak = random.choice(CONTRAST_WEAKNESSES)
            end = random.choice(CONTRAST_ENDINGS)

            text = f"{text} {conn} {weak} {end}"

    return text, label

aug_texts, aug_labels = [], []

for t, l in zip(df["text"], df["label"]):
    new_t, new_l = augment(str(t), l)
    aug_texts.append(new_t)
    aug_labels.append(new_l)

df["text"] = aug_texts
df["label"] = aug_labels

# =========================
# 5. SPLIT
# =========================
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# =========================
# 6. DATASET
# =========================
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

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

train_loader = DataLoader(TwitterDataset(train_texts, train_labels, tokenizer),
                          batch_size=32, shuffle=True)

val_loader = DataLoader(TwitterDataset(val_texts, val_labels, tokenizer),
                        batch_size=32)

# =========================
# 7. MODEL
# =========================
model = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=2)
model.to(device)

optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

epochs = 4
total_steps = len(train_loader) * epochs

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps
)

# Focal Loss
class FocalLoss(torch.nn.Module):
    def __init__(self, gamma=2):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()

criterion = FocalLoss()
scaler = torch.amp.GradScaler("cuda")

# =========================
# 8. TRAINING
# =========================
for epoch in range(epochs):

    model.train()
    total_loss = 0

    loop = tqdm(train_loader)

    for batch in loop:
        optimizer.zero_grad()
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.amp.autocast("cuda"):
            outputs = model(**batch)
            loss = criterion(outputs.logits, batch["labels"])

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        loop.set_description(f"Epoch {epoch+1}")
        loop.set_postfix(loss=loss.item())

    print(f"\nEpoch {epoch+1} Train Loss: {total_loss/len(train_loader):.4f}")

    # Validation
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=1)
            correct += (preds == batch["labels"]).sum().item()
            total += batch["labels"].size(0)

    print(f"Epoch {epoch+1} Val Acc: {correct/total:.4f}\n")

# =========================
# 9. SAVE
# =========================
model.save_pretrained("roberta_sentiment_100k")
tokenizer.save_pretrained("roberta_sentiment_100k")

print("✅ Training complete. Model saved.")