"""
Evaluación del pipeline completo.
Combina NER y sentiment sobre el gold standard e imprime un reporte consolidado.
"""
import json
import os
import pandas as pd
from sklearn.metrics import classification_report

from ner import build_ner_pipeline, evaluate_ner, GOLD_PATH as NER_GOLD_PATH
from sentiment import (
    build_finbert_pipeline,
    build_roberta_pipeline,
    finbert_label,
    roberta_label,
    compare_models,
    run_sentiment,
)

SENTIMENT_GOLD_PATH = os.path.join(
    os.path.dirname(__file__), "..", "dataset", "gold_standard_sentiment.json"
)


def evaluate_sentiment_gold(gold_path=SENTIMENT_GOLD_PATH):
    """
    Evalúa FinBERT y RoBERTa contra etiquetas de sentimiento anotadas manualmente.

    El JSON tiene la estructura:
      [{"text": "...", "label": "positive|neutral|negative"}, ...]
    """
    if not os.path.exists(gold_path):
        raise FileNotFoundError(
            f"Gold standard de sentiment no encontrado en {gold_path}. "
            "Generalo con create_sentiment_gold_template()."
        )

    with open(gold_path, encoding="utf-8") as f:
        gold = json.load(f)

    df = pd.DataFrame(gold)
    finbert_pipe = build_finbert_pipeline()
    roberta_pipe = build_roberta_pipeline()

    df["finbert_label"] = df["text"].apply(lambda t: finbert_label(t, finbert_pipe))
    df["roberta_label"] = df["text"].apply(lambda t: roberta_label(t, roberta_pipe))

    results = {}
    for model in ("finbert", "roberta"):
        pred_col = f"{model}_label"
        report = classification_report(
            df["label"],
            df[pred_col],
            labels=["positive", "neutral", "negative"],
            output_dict=True,
        )
        results[model] = {"macro_f1": round(report["macro avg"]["f1-score"], 4)}
        print(f"[{model.upper()}] Macro-F1: {results[model]['macro_f1']}")

    winner = max(results, key=lambda m: results[m]["macro_f1"])
    print(f"\nMejor modelo: {winner.upper()}")
    return results


def create_sentiment_gold_template(df: pd.DataFrame, n=100, output_path=SENTIMENT_GOLD_PATH, text_col="text_clean"):
    """
    Genera plantilla JSON para anotación manual de sentimiento.
    El campo 'label' queda vacío (anotador debe elegir: positive/neutral/negative).
    """
    sample = df.sample(n=n, random_state=99)[[text_col]].rename(columns={text_col: "text"})
    records = [{"text": row["text"], "label": ""} for _, row in sample.iterrows()]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Plantilla de sentiment guardada en {output_path} ({n} noticias).")


def run_full_evaluation():
    """Corre evaluación completa de NER y sentiment contra gold standards."""
    ner_pipe = build_ner_pipeline()

    print("=" * 50)
    print("NER — Evaluación contra gold standard")
    print("=" * 50)
    ner_metrics = evaluate_ner(ner_pipe)

    print("\n" + "=" * 50)
    print("Sentiment — Evaluación contra gold standard")
    print("=" * 50)
    sentiment_metrics = evaluate_sentiment_gold()

    return {"ner": ner_metrics, "sentiment": sentiment_metrics}


if __name__ == "__main__":
    run_full_evaluation()
