import pandas as pd
import re
import html
import nltk
from nltk.corpus import stopwords
import os

nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

# --- Carga ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset", "ag_news")

def clean_text(text):
    text = html.unescape(text)           # &amp; → &
    text = re.sub(r"<.*?>", "", text)    # tags HTML
    text = re.sub(r"[^a-zA-Z0-9 .,]", " ", text)  # caracteres raros
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_data(split="train"):
    train_path = os.path.join(DATA_DIR, f"{split}.csv")
    df = pd.read_csv(train_path)
    # Mapeo de clases
    class_map = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
    df["category"] = df.iloc[:, 0].map(class_map)
    df = df[df["category"].isin(["Business", "Sci/Tech"])].reset_index(drop=True)
    df["text_raw"] = df["Title"] + ". " + df["Description"]
    df["text_clean"] = df["text_raw"].apply(clean_text)
    return df

if __name__ == "__main__":
    df = load_data("train")
    print(f'Filas cargadas: {len(df)}')
    print(df.head())    
