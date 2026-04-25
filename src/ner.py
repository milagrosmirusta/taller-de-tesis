"""
NER con dslim/bert-base-NER.
Extrae entidades ORG de noticias y evalúa sobre gold standard anotado manualmente.
"""
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
from tqdm import tqdm
import pandas as pd
import json
import os

MODEL_NAME = "dslim/bert-base-NER"

def build_ner_pipeline():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
    return pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
    )

def extract_orgs(text: str, ner_pipe) -> list[str]:
    results = ner_pipe(text[:512])
    return [r["word"] for r in results if r["entity_group"] == "ORG"]

def run_ner(df: pd.DataFrame, ner_pipe, text_col="text_clean") -> pd.DataFrame:
    tqdm.pandas(desc="NER")
    df = df.copy()
    df["orgs"] = df[text_col].progress_apply(lambda t: extract_orgs(t, ner_pipe))
    return df


# ---------------------------------------------------------------------------
# Evaluación sobre gold standard
# ---------------------------------------------------------------------------

GOLD_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset", "gold_standard.json")

def evaluate_ner(ner_pipe, gold_path=GOLD_PATH):
    """
    Calcula precisión, recall y F1 a nivel token sobre el gold standard.

    El gold standard es un JSON con la estructura:
      [{"text": "...", "orgs": ["Apple", "Google"]}, ...]
    """
    if not os.path.exists(gold_path):
        raise FileNotFoundError(
            f"Gold standard no encontrado en {gold_path}. "
            "Generá el archivo con create_gold_standard_template() y anotalo manualmente."
        )

    with open(gold_path, encoding="utf-8") as f:
        gold = json.load(f)

    tp = fp = fn = 0
    for item in gold:
        predicted = set(e.strip().lower() for e in extract_orgs(item["text"], ner_pipe))
        expected = set(e.strip().lower() for e in item["orgs"])
        tp += len(predicted & expected)
        fp += len(predicted - expected)
        fn += len(expected - predicted)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    metrics = {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}
    print(f"[NER eval] P={precision:.3f}  R={recall:.3f}  F1={f1:.3f}  (n={len(gold)})")
    return metrics


def create_gold_standard_template(df: pd.DataFrame, n=100, output_path=GOLD_PATH, text_col="text_clean"):
    """
    Genera una plantilla JSON con n noticias aleatorias para anotación manual.
    El campo 'orgs' queda vacío para que el anotador lo complete.
    """
    sample = df.sample(n=n, random_state=42)[[text_col]].rename(columns={text_col: "text"})
    records = [{"text": row["text"], "orgs": []} for _, row in sample.iterrows()]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Plantilla guardada en {output_path} ({n} noticias). Completá el campo 'orgs' manualmente.")


if __name__ == "__main__":
    from load_data import load_data

    df = load_data("train")
    ner_pipe = build_ner_pipeline()

    # Correr NER sobre muestra pequeña para demo
    sample = df.head(200).copy()
    result = run_ner(sample, ner_pipe)
    print(result[["text_clean", "orgs"]].head())

    # Generar plantilla de gold standard si no existe
    if not os.path.exists(GOLD_PATH):
        create_gold_standard_template(df, n=100)
    else:
        evaluate_ner(ner_pipe)
