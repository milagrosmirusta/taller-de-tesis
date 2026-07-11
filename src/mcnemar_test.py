"""

Evalúa las hipótesis H1 y H2 (Sección 3 del informe) mediante el test de
McNemar sobre las predicciones de los tres sistemas (RoBERTa, FinBERT,
Híbrido) sobre el gold standard de 100 oraciones.

Input:  ../dataset/results/predictions.csv
Output: imprime en consola los resultados del test para cada comparación
        y los guarda en ../dataset/results/mcnemar_results.json
"""

import pandas as pd
import json
from scipy.stats import binomtest

PREDICTIONS_PATH = "../dataset/results/predictions.csv"
OUTPUT_PATH = "../dataset/results/mcnemar_results.json"


def mcnemar_test(df: pd.DataFrame, pred_col_a: str, pred_col_b: str) -> dict:
    """
    Aplica el test de McNemar exacto (binomial) entre dos columnas de
    predicción, comparando cada una contra la etiqueta verdadera.

    Retorna un diccionario con los pares discordantes y el p-valor.
    """
    correct_a = df[pred_col_a] == df["label_true"]
    correct_b = df[pred_col_b] == df["label_true"]

    # Pares discordantes: casos donde un sistema acierta y el otro no
    solo_a = int((correct_a & ~correct_b).sum())
    solo_b = int((correct_b & ~correct_a).sum())
    n_discordantes = solo_a + solo_b

    if n_discordantes == 0:
        return {
            "solo_a": solo_a, "solo_b": solo_b,
            "n_discordantes": 0, "p_value": None,
            "nota": "Sin pares discordantes, test no aplicable."
        }

    result = binomtest(min(solo_a, solo_b), n_discordantes, p=0.5,
                        alternative="two-sided")

    return {
        "solo_a": solo_a,
        "solo_b": solo_b,
        "n_discordantes": n_discordantes,
        "p_value": round(result.pvalue, 4),
    }


def main():
    df = pd.read_csv(PREDICTIONS_PATH)

    resultados = {
        "H1_roberta_vs_finbert": mcnemar_test(df, "roberta_pred", "finbert_pred"),
        "H2_finbert_vs_hybrid": mcnemar_test(df, "finbert_pred", "hybrid_pred"),
        "extra_roberta_vs_hybrid": mcnemar_test(df, "roberta_pred", "hybrid_pred"),
    }

    for nombre, r in resultados.items():
        print(f"\n=== {nombre} ===")
        print(f"Discordantes: {r['solo_a']} vs {r['solo_b']} (n={r['n_discordantes']})")
        print(f"p-valor (McNemar exacto): {r['p_value']}")

    with open(OUTPUT_PATH, "w") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"\nResultados guardados en {OUTPUT_PATH}")


if __name__ == "__main__":
    main()