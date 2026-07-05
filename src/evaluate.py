"""
Evaluación de sentimiento sobre el gold standard.
Compara RoBERTa, FinBERT y el sistema híbrido FinBERT+LLM.

La precisión del NER se evalúa por separado con ner_precision.py
(ver README), ya que usa un criterio de anotación manual distinto
(correcto/incorrecto por mención) en vez de las etiquetas de sentimiento.
"""
import json
import os
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import pandas as pd
from sklearn.metrics import classification_report, f1_score

from sentiment import (
    build_finbert_pipeline,
    build_roberta_pipeline,
    finbert_label,
    roberta_label,
)

SENTIMENT_GOLD_PATH = os.path.join(
    os.path.dirname(__file__), "..", "dataset", "gold_standard_sentiment.json"
)


def load_annotated_gold(gold_path=SENTIMENT_GOLD_PATH) -> list[dict]:
    if not os.path.exists(gold_path):
        raise FileNotFoundError(
            f"Gold standard no encontrado en {gold_path}. "
            "Generalo con: python create_gold_standard.py"
        )
    with open(gold_path, encoding="utf-8") as f:
        gold = json.load(f)
    labeled = [r for r in gold if r.get("label") in ("positive", "neutral", "negative")]
    print(f"[Gold] Registros anotados: {len(labeled)}/{len(gold)}")
    return labeled


def evaluate_sentiment_gold(gold_path=SENTIMENT_GOLD_PATH, threshold: float = 0.80):
    """
    Evalúa RoBERTa, FinBERT y el sistema híbrido sobre el gold standard.
    Imprime Macro-F1 de cada modelo y devuelve un dict con los resultados.
    """
    from hybrid_agent import (
        build_finbert_pipeline as build_finbert_all_scores,
        sweep_thresholds,
        run_hybrid_on_gold,
    )

    gold = load_annotated_gold(gold_path)
    if not gold:
        print("No hay registros anotados. Completá el campo 'label' en el gold standard.")
        return {}

    # --- RoBERTa y FinBERT ---
    print("\nCargando modelos...")
    finbert_pipe = build_finbert_pipeline()
    roberta_pipe = build_roberta_pipeline()

    labels_true = [r["label"] for r in gold]
    texts = [r["text"] for r in gold]

    print("Corriendo FinBERT...")
    fb_preds = [finbert_label(t, finbert_pipe) for t in texts]
    print("Corriendo RoBERTa...")
    rb_preds = [roberta_label(t, roberta_pipe) for t in texts]

    results = {}
    for model_name, preds in [("finbert", fb_preds), ("roberta", rb_preds)]:
        report = classification_report(
            labels_true, preds,
            labels=["positive", "neutral", "negative"],
            output_dict=True,
        )
        macro_f1 = round(report["macro avg"]["f1-score"], 4)
        results[model_name] = {"macro_f1": macro_f1, "report": report}
        print(f"\n[{model_name.upper()}] Macro-F1: {macro_f1}")
        print(classification_report(
            labels_true, preds,
            labels=["positive", "neutral", "negative"],
        ))

    # --- Hybrid sweep ---
    print("\n--- Sweep de umbrales para el sistema híbrido ---")
    sweep = sweep_thresholds(gold)

    best = max(sweep, key=lambda r: r["macro_f1"])
    results["hybrid_sweep"] = sweep
    results["hybrid_best"] = best
    print(f"\nMejor umbral: {best['threshold']} → Macro-F1={best['macro_f1']} | LLM rate={best['llm_rate']:.1%}")

    # --- Hybrid con umbral elegido ---
    print(f"\n--- Híbrido con threshold={threshold} ---")
    hybrid_records = run_hybrid_on_gold(gold, threshold=threshold)
    hybrid_preds = [r["hybrid_label"] for r in hybrid_records]
    hybrid_f1 = round(f1_score(
        labels_true, hybrid_preds,
        labels=["positive", "neutral", "negative"],
        average="macro",
        zero_division=0,
    ), 4)
    results["hybrid"] = {"macro_f1": hybrid_f1, "threshold": threshold}
    print(f"[HYBRID threshold={threshold}] Macro-F1: {hybrid_f1}")

    # --- Resumen final ---
    print("\n" + "=" * 50)
    print("RESUMEN — Comparación de modelos")
    print("=" * 50)
    print(f"  RoBERTa:              Macro-F1 = {results['roberta']['macro_f1']}")
    print(f"  FinBERT:              Macro-F1 = {results['finbert']['macro_f1']}")
    print(f"  Híbrido (t={threshold}): Macro-F1 = {hybrid_f1}")
    print(f"  Mejor umbral hallado: {best['threshold']} (Macro-F1={best['macro_f1']})")

    return results


def run_full_evaluation(threshold: float = 0.80):
    """Corre la evaluación de sentiment (RoBERTa / FinBERT / Híbrido)."""
    print("=" * 50)
    print("Sentiment — Evaluación RoBERTa / FinBERT / Híbrido")
    print("=" * 50)
    sentiment_metrics = evaluate_sentiment_gold(threshold=threshold)

    return {"sentiment": sentiment_metrics}


if __name__ == "__main__":
    run_full_evaluation()
