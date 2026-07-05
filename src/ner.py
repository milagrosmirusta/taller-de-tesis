"""
NER con dslim/bert-base-NER.
Extrae entidades ORG de noticias.

La precisión del NER se evalúa por separado con ner_precision.py
(build + eval sobre dataset/gold_standard_sentiment.json anotado a mano).
"""
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
from tqdm import tqdm
import pandas as pd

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


if __name__ == "__main__":
    from load_data import load_data

    df = load_data("train")
    ner_pipe = build_ner_pipeline()

    # Correr NER sobre muestra pequeña para demo
    sample = df.head(200).copy()
    result = run_ner(sample, ner_pipe)
    print(result[["text_clean", "orgs"]].head())
