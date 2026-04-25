"""
Sentiment Analysis: RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest) vs VADER.
Compara ambos modelos sobre noticias de negocios y reporta métricas de acuerdo.
"""
import pandas as pd
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
import numpy as np


ROBERTA_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

LABEL_MAP_ROBERTA = {
    "positive": "positive",
    "neutral": "neutral",
    "negative": "negative",
}

# ---------------------------------------------------------------------------
# VADER
# ---------------------------------------------------------------------------

def build_vader():
    return SentimentIntensityAnalyzer()

def vader_label(text: str, analyzer: SentimentIntensityAnalyzer) -> str:
    score = analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "positive"
    elif score <= -0.05:
        return "negative"
    return "neutral"

def vader_score(text: str, analyzer: SentimentIntensityAnalyzer) -> float:
    return analyzer.polarity_scores(text)["compound"]


# ---------------------------------------------------------------------------
# RoBERTa
# ---------------------------------------------------------------------------

def build_roberta_pipeline():
    return pipeline(
        "sentiment-analysis",
        model=ROBERTA_MODEL,
        truncation=True,
        max_length=512,
    )

def roberta_label(text: str, roberta_pipe) -> str:
    result = roberta_pipe(text[:512])[0]
    return LABEL_MAP_ROBERTA.get(result["label"].lower(), result["label"].lower())

def roberta_score(text: str, roberta_pipe) -> float:
    result = roberta_pipe(text[:512])[0]
    label = result["label"].lower()
    score = result["score"]
    return score if label == "positive" else (-score if label == "negative" else 0.0)


# ---------------------------------------------------------------------------
# Pipeline combinado
# ---------------------------------------------------------------------------

def run_sentiment(df: pd.DataFrame, text_col="text_clean") -> pd.DataFrame:
    """Anota el DataFrame con labels y scores de ambos modelos."""
    analyzer = build_vader()
    roberta_pipe = build_roberta_pipeline()
    df = df.copy()

    tqdm.pandas(desc="VADER")
    df["vader_label"] = df[text_col].progress_apply(lambda t: vader_label(t, analyzer))
    df["vader_score"] = df[text_col].apply(lambda t: vader_score(t, analyzer))

    tqdm.pandas(desc="RoBERTa")
    df["roberta_label"] = df[text_col].progress_apply(lambda t: roberta_label(t, roberta_pipe))
    df["roberta_score"] = df[text_col].apply(lambda t: roberta_score(t, roberta_pipe))

    return df


# ---------------------------------------------------------------------------
# Comparación / evaluación
# ---------------------------------------------------------------------------

def compare_models(df: pd.DataFrame) -> dict:
    """
    Reporta acuerdo entre modelos y distribución de sentimiento.
    En ausencia de labels manuales, el acuerdo inter-modelo sirve como proxy
    de consistencia (no reemplaza la evaluación contra gold standard).
    """
    agreement = (df["vader_label"] == df["roberta_label"]).mean()

    dist_vader = df["vader_label"].value_counts(normalize=True).round(3).to_dict()
    dist_roberta = df["roberta_label"].value_counts(normalize=True).round(3).to_dict()

    metrics = {
        "agreement_rate": round(agreement, 4),
        "vader_distribution": dist_vader,
        "roberta_distribution": dist_roberta,
        "n": len(df),
    }

    print(f"[Sentiment] Acuerdo VADER–RoBERTa: {agreement:.1%} (n={len(df)})")
    print(f"  VADER:   {dist_vader}")
    print(f"  RoBERTa: {dist_roberta}")
    return metrics


def evaluate_against_gold(df_gold: pd.DataFrame, label_col_true="label_true") -> dict:
    """
    Evalúa ambos modelos contra etiquetas manuales (gold standard de sentiment).
    df_gold debe tener columnas: label_true, vader_label, roberta_label.
    """
    from sklearn.metrics import classification_report

    results = {}
    for model in ("vader", "roberta"):
        pred_col = f"{model}_label"
        report = classification_report(
            df_gold[label_col_true],
            df_gold[pred_col],
            labels=["positive", "neutral", "negative"],
            output_dict=True,
        )
        results[model] = {
            "macro_f1": round(report["macro avg"]["f1-score"], 4),
            "report": report,
        }
        print(f"\n[{model.upper()}] Macro-F1: {results[model]['macro_f1']}")

    winner = max(results, key=lambda m: results[m]["macro_f1"])
    print(f"\nMejor modelo sobre gold standard: {winner.upper()}")
    return results


if __name__ == "__main__":
    from load_data import load_data

    df = load_data("train")
    sample = df.head(500).copy()
    result = run_sentiment(sample)
    compare_models(result)
