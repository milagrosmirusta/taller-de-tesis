"""
Matrices de confusión de RoBERTa, FinBERT e Híbrido sobre el gold standard,
más candidatos pre-filtrados para el análisis de errores cualitativo.

Reusa las predicciones ya calculadas en dataset/results/evaluation_results.json
(hybrid_records_t080, el umbral canónico del sistema híbrido: texto, entidad,
label verdadero, predicción de FinBERT, predicción del híbrido y si vino de
FinBERT o del LLM) para no volver a llamar al agente Claude. Solo se recalcula
RoBERTa, que es determinístico y no estaba guardado por ejemplo (solo su
reporte agregado).

Salidas:
  dataset/results/predictions.csv        -> tabla con las 3 predicciones + label verdadero
  dataset/results/confusion_matrices.json -> matrices de confusión (arrays) por sistema
  dataset/fig_confusion_matrices.png      -> heatmaps de las 3 matrices (mismo estilo que las otras fig_*.png)
  Candidatos para análisis de errores (B), impresos por consola:
    - RoBERTa falló y el Híbrido acertó
    - Los tres sistemas discreparon entre sí
    - Casos derivados al LLM (hybrid_source == "llm"), separados por acierto/error
"""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix

from sentiment import build_roberta_pipeline, roberta_label

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset", "results", "evaluation_results.json")
PREDICTIONS_CSV = os.path.join(os.path.dirname(__file__), "..", "dataset", "results", "predictions.csv")
CM_JSON = os.path.join(os.path.dirname(__file__), "..", "dataset", "results", "confusion_matrices.json")
CM_FIG = os.path.join(os.path.dirname(__file__), "..", "dataset", "fig_confusion_matrices.png")

LABELS = ["positive", "neutral", "negative"]
SYSTEM_TITLES = {
    "roberta_pred": "RoBERTa",
    "finbert_pred": "FinBERT",
    "hybrid_pred": "Híbrido (FinBERT + LLM)",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def build_predictions_table() -> pd.DataFrame:
    with open(RESULTS_PATH, encoding="utf-8") as f:
        results = json.load(f)

    records = results["hybrid_records_t080"]

    print(f"Corriendo RoBERTa sobre {len(records)} oraciones (única predicción que faltaba)...")
    roberta_pipe = build_roberta_pipeline()
    for r in records:
        r["roberta_pred"] = roberta_label(r["text"], roberta_pipe)

    df = pd.DataFrame([{
        "text": r["text"],
        "entity": r["entity"],
        "label_true": r["label"],
        "roberta_pred": r["roberta_pred"],
        "finbert_pred": r["hybrid_finbert_label"],
        "hybrid_pred": r["hybrid_label"],
        "hybrid_source": r["hybrid_source"],
        "hybrid_reasoning": r["hybrid_reasoning"],
    } for r in records])

    os.makedirs(os.path.dirname(PREDICTIONS_CSV), exist_ok=True)
    df.to_csv(PREDICTIONS_CSV, index=False)
    print(f"Tabla de predicciones guardada en {PREDICTIONS_CSV} ({len(df)} filas)")
    return df


def build_confusion_matrices(df: pd.DataFrame) -> dict:
    matrices = {}
    for system in ("roberta_pred", "finbert_pred", "hybrid_pred"):
        cm = confusion_matrix(df["label_true"], df[system], labels=LABELS)
        matrices[system] = cm.tolist()
        print(f"\n[{system}] filas=verdadero, columnas=predicho, orden={LABELS}")
        print(pd.DataFrame(cm, index=LABELS, columns=LABELS))

    with open(CM_JSON, "w", encoding="utf-8") as f:
        json.dump({"labels": LABELS, "matrices": matrices}, f, indent=2, ensure_ascii=False)
    print(f"\nMatrices guardadas en {CM_JSON}")
    return matrices


def plot_confusion_matrices(matrices: dict, output_path=CM_FIG):
    """
    Heatmaps de las 3 matrices de confusión, uno al lado del otro.
    Escala de color secuencial (un solo hue, claro->oscuro) porque cada celda
    representa una magnitud (cantidad de casos), no una categoría.
    """
    systems = ["roberta_pred", "finbert_pred", "hybrid_pred"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

    for ax, system in zip(axes, systems):
        cm = matrices[system]
        vmax = max(max(row) for row in cm)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                value = cm[i][j]
                # texto claro sobre celdas oscuras, oscuro sobre celdas claras
                color = "white" if value > vmax * 0.6 else "#2c3e50"
                weight = "bold" if i == j else "normal"
                ax.text(j, i, str(value), ha="center", va="center", color=color, fontweight=weight)

        ax.set_xticks(range(len(LABELS)))
        ax.set_yticks(range(len(LABELS)))
        ax.set_xticklabels(LABELS, rotation=20)
        ax.set_yticklabels(LABELS)
        ax.set_xlabel("Predicho")
        if system == "roberta_pred":
            ax.set_ylabel("Verdadero")
        ax.set_title(SYSTEM_TITLES[system])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle("Matrices de confusión por sistema (n=100, híbrido con umbral=0.80)", y=1.03)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)
    print(f"\nFigura guardada en {output_path}")


def print_error_candidates(df: pd.DataFrame):
    print("\n" + "=" * 70)
    print("CANDIDATOS PARA ANÁLISIS DE ERRORES (leer y categorizar estos, no los 99)")
    print("=" * 70)

    roberta_wrong = df["roberta_pred"] != df["label_true"]
    hybrid_right = df["hybrid_pred"] == df["label_true"]

    print(f"\n--- RoBERTa falló, Híbrido acertó (n={ (roberta_wrong & hybrid_right).sum() }) ---")
    for _, r in df[roberta_wrong & hybrid_right].iterrows():
        print(f"  [{r['label_true']} | RoBERTa={r['roberta_pred']} | Híbrido={r['hybrid_pred']} vía {r['hybrid_source']}] "
              f"entidad='{r['entity']}' — {r['text'][:100]}")

    all_disagree = (df["roberta_pred"] != df["finbert_pred"]) & \
                   (df["finbert_pred"] != df["hybrid_pred"]) & \
                   (df["roberta_pred"] != df["hybrid_pred"])
    print(f"\n--- Los tres sistemas discreparon entre sí (n={all_disagree.sum()}) ---")
    for _, r in df[all_disagree].iterrows():
        print(f"  [verdadero={r['label_true']} | RoBERTa={r['roberta_pred']} | FinBERT={r['finbert_pred']} | Híbrido={r['hybrid_pred']}] "
              f"entidad='{r['entity']}' — {r['text'][:100]}")

    llm_cases = df[df["hybrid_source"] == "llm"]
    llm_right = llm_cases["hybrid_pred"] == llm_cases["label_true"]
    print(f"\n--- Casos derivados al LLM (n={len(llm_cases)}, acertó en {llm_right.sum()}) ---")
    print("  Acertó el LLM (FinBERT no llegaba al umbral de confianza):")
    for _, r in llm_cases[llm_right].iterrows():
        print(f"    [verdadero={r['label_true']}] entidad='{r['entity']}' — razonamiento: {r['hybrid_reasoning']}")
    print("  Falló también el LLM:")
    for _, r in llm_cases[~llm_right].iterrows():
        print(f"    [verdadero={r['label_true']} | LLM dijo {r['hybrid_pred']}] entidad='{r['entity']}' — razonamiento: {r['hybrid_reasoning']}")
        print(f"      texto: {r['text'][:150]}")


if __name__ == "__main__":
    df = build_predictions_table()
    matrices = build_confusion_matrices(df)
    plot_confusion_matrices(matrices)
    print_error_candidates(df)
