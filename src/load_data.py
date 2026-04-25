import pandas as pd
import re
import html
import nltk
from nltk.corpus import stopwords
import os

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset", "ag_news")

# Patrones típicos de publinotas / contenido patrocinado.
# Limitación conocida: AG News no etiqueta contenido patrocinado explícitamente;
# este filtro heurístico es una aproximación conservadora.
# 'advertising/advertisement' excluido del filtro: genera 434 falsos positivos
# (artículos sobre la industria publicitaria que usan el término en contexto editorial).
SPONSORED_PATTERNS = re.compile(
    r"\b(press release|sponsored|paid content|"
    r"business wire|pr newswire|globe newswire|businesswire|prnewswire)\b",
    re.IGNORECASE,
)

def clean_text(text):
    text = html.unescape(text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z0-9 .,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def is_sponsored(text: str) -> bool:
    return bool(SPONSORED_PATTERNS.search(text))

def load_data(split="train", filter_sponsored=True):
    path = os.path.join(DATA_DIR, f"{split}.csv")
    df = pd.read_csv(path)
    class_map = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
    df["category"] = df.iloc[:, 0].map(class_map)
    df = df[df["category"] == "Business"].reset_index(drop=True)
    df["text_raw"] = df["Title"] + ". " + df["Description"]

    if filter_sponsored:
        before = len(df)
        df = df[~df["text_raw"].apply(is_sponsored)].reset_index(drop=True)
        print(f"[load_data] Publinotas filtradas: {before - len(df)} ({before} → {len(df)})")

    df["text_clean"] = df["text_raw"].apply(clean_text)
    return df

if __name__ == "__main__":
    df = load_data("train")
    print(f"Filas cargadas: {len(df)}")
    print(df.head())
