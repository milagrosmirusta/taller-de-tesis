"""
Sentiment Analysis: FinBERT vs RoBERTa sobre noticias de negocios.

FinBERT (ProsusAI/finbert): modelo específico de dominio financiero.
RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest): modelo de propósito general.

La comparación permite evaluar si el pre-entrenamiento en texto financiero
mejora el rendimiento sobre noticias de negocios respecto a un modelo general.
"""
import pandas as pd
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch


FINBERT_MODEL = "ProsusAI/finbert"
ROBERTA_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# FinBERT outputs: 'positive', 'negative', 'neutral' (ya en minúsculas)
# RoBERTa outputs: 'positive', 'neutral', 'negative' (ya en minúsculas)


# ---------------------------------------------------------------------------
# FinBERT
# ---------------------------------------------------------------------------

def build_finbert_pipeline():
    return pipeline(
        "sentiment-analysis",
        model=FINBERT_MODEL,
        truncation=True,
        max_length=512,
    )

def finbert_label(text: str, finbert_pipe) -> str:
    return finbert_pipe(text[:512])[0]["label"].lower()

def finbert_score(text: str, finbert_pipe) -> float:
    result = finbert_pipe(text[:512])[0]
    label = result["label"].lower()
    score = result["score"]
    return score if label == "positive" else (-score if label == "negative" else 0.0)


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
    return roberta_pipe(text[:512])[0]["label"].lower()

def roberta_score(text: str, roberta_pipe) -> float:
    result = roberta_pipe(text[:512])[0]
    label = result["label"].lower()
    score = result["score"]
    return score if label == "positive" else (-score if label == "negative" else 0.0)


# ---------------------------------------------------------------------------
# Pipeline combinado
# ---------------------------------------------------------------------------

def run_sentiment(df: pd.DataFrame, text_col="text_clean") -> pd.DataFrame:
    """Anota el DataFrame con labels y scores de FinBERT y RoBERTa."""
    finbert_pipe = build_finbert_pipeline()
    roberta_pipe = build_roberta_pipeline()
    df = df.copy()

    tqdm.pandas(desc="FinBERT")
    df["finbert_label"] = df[text_col].progress_apply(lambda t: finbert_label(t, finbert_pipe))
    df["finbert_score"] = df[text_col].apply(lambda t: finbert_score(t, finbert_pipe))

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
    agreement = (df["finbert_label"] == df["roberta_label"]).mean()

    dist_finbert = df["finbert_label"].value_counts(normalize=True).round(3).to_dict()
    dist_roberta = df["roberta_label"].value_counts(normalize=True).round(3).to_dict()

    metrics = {
        "agreement_rate": round(agreement, 4),
        "finbert_distribution": dist_finbert,
        "roberta_distribution": dist_roberta,
        "n": len(df),
    }

    print(f"[Sentiment] Acuerdo FinBERT–RoBERTa: {agreement:.1%} (n={len(df)})")
    print(f"  FinBERT: {dist_finbert}")
    print(f"  RoBERTa: {dist_roberta}")
    return metrics


def evaluate_against_gold(df_gold: pd.DataFrame, label_col_true="label_true") -> dict:
    """
    Evalúa ambos modelos contra etiquetas manuales (gold standard de sentiment).
    df_gold debe tener columnas: label_true, finbert_label, roberta_label.
    """
    from sklearn.metrics import classification_report

    results = {}
    for model in ("finbert", "roberta"):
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
