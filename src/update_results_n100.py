"""
Script de un solo uso: incorpora el registro 100 (recién anotado, entidad
'Supreme Court') a dataset/results/evaluation_results.json sin recalcular
los 99 registros existentes (deterministicos, ya computados con temperatura=0).

Solo se hace UNA llamada nueva al LLM (si la confianza de FinBERT en el
registro 100 no alcanza 0.80), reusando ese resultado para los umbrales
0.80 y 0.90 cuando corresponda.

No se actualiza 'sweep' (deja n=99): agregar un registro no cambia la
conclusión sobre el umbral óptimo y recalcularlo completo implicaría
volver a llamar al LLM para los ~50 registros que nunca pasaron por él
en el run original (costo/beneficio no lo justifica).
"""
import json
import os

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import anthropic
from sklearn.metrics import classification_report, f1_score

from sentiment import build_roberta_pipeline, roberta_label
from hybrid_agent import build_finbert_pipeline, _finbert_predict, _call_llm_agent, CLAUDE_MODEL

GOLD_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset", "gold_standard_sentiment.json")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset", "results", "evaluation_results.json")
PREDICTIONS_CSV = os.path.join(os.path.dirname(__file__), "..", "dataset", "results", "predictions.csv")
LABELS = ["positive", "neutral", "negative"]


def main():
    with open(GOLD_PATH, encoding="utf-8") as f:
        gold = json.load(f)
    with open(RESULTS_PATH, encoding="utf-8") as f:
        R = json.load(f)

    # Los 99 registros existentes no tienen "roberta_pred" guardado en el JSON
    # (solo se calculó y guardó en predictions.csv vía confusion_matrix.py).
    import pandas as pd
    roberta_by_text = dict(zip(pd.read_csv(PREDICTIONS_CSV)["text"], pd.read_csv(PREDICTIONS_CSV)["roberta_pred"]))
    for r in R["hybrid_records_t090"]:
        r.setdefault("roberta_pred", roberta_by_text.get(r["text"]))

    existing_texts = {r["text"] for r in R["hybrid_records_t090"]}
    new_records = [r for r in gold if r["text"] not in existing_texts and r.get("label") in LABELS]
    if not new_records:
        print("No hay registros nuevos respecto a evaluation_results.json.")
        return
    print(f"Registro(s) nuevo(s) detectado(s): {len(new_records)}")

    finbert_pipe = build_finbert_pipeline()
    roberta_pipe = build_roberta_pipeline()
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    new_t080_records = []
    for rec in new_records:
        text, entity, true_label = rec["text"], rec.get("entity", ""), rec["label"]
        fb_label, fb_conf = _finbert_predict(text, finbert_pipe)
        rb_label = roberta_label(text, roberta_pipe)

        llm_result = None
        if fb_conf < 0.90:
            llm_result = _call_llm_agent(text, entity, client)
            print(f"  [LLM llamado] entidad='{entity}' -> {llm_result['label']}")

        def hybrid_at(threshold):
            if fb_conf >= threshold:
                return {"label": fb_label, "source": "finbert", "reasoning": None}
            return {"label": llm_result["label"], "source": "llm", "reasoning": llm_result["reasoning"]}

        h90 = hybrid_at(0.90)
        h80 = hybrid_at(0.80)

        base_record = {
            "text": text, "entity": entity, "all_orgs": rec.get("all_orgs", []), "label": true_label,
            "roberta_pred": rb_label,
        }

        record_t090 = {
            **base_record,
            "hybrid_label": h90["label"], "hybrid_source": h90["source"],
            "hybrid_finbert_label": fb_label, "hybrid_finbert_confidence": round(fb_conf, 4),
            "hybrid_reasoning": h90["reasoning"],
        }
        record_t080 = {
            **base_record,
            "hybrid_label": h80["label"], "hybrid_source": h80["source"],
            "hybrid_finbert_label": fb_label, "hybrid_finbert_confidence": round(fb_conf, 4),
            "hybrid_reasoning": h80["reasoning"],
        }

        R["hybrid_records_t090"].append(record_t090)
        new_t080_records.append(record_t080)

    n_old = len(R["hybrid_records_t090"]) - len(new_records)

    # --- Reconstruir hybrid_records_t080 para TODOS los registros ---
    # (evaluation_results.json original solo guardaba el agregado de t080,
    # no la lista por registro; se deriva de hybrid_records_t090 sin nuevas
    # llamadas al LLM: si confianza>=0.80 se usa FinBERT directo, si no, se
    # reusa la misma respuesta del LLM ya guardada en t090 para ese registro
    # -- válido porque confianza<0.80 implica confianza<0.90 también).
    hybrid_records_t080 = []
    for r in R["hybrid_records_t090"][:n_old]:
        if r["hybrid_finbert_confidence"] >= 0.80:
            label, source, reasoning = r["hybrid_finbert_label"], "finbert", None
        else:
            label, source, reasoning = r["hybrid_label"], "llm", r["hybrid_reasoning"]
        hybrid_records_t080.append({**r, "hybrid_label": label, "hybrid_source": source, "hybrid_reasoning": reasoning})
    hybrid_records_t080.extend(new_t080_records)
    R["hybrid_records_t080"] = hybrid_records_t080

    # --- Recalcular agregados sobre los 100 registros ---
    records = R["hybrid_records_t090"]
    labels_true = [r["label"] for r in records]
    roberta_preds = [r["roberta_pred"] for r in records]
    finbert_preds = [r["hybrid_finbert_label"] for r in records]

    R["n"] = len(records)
    R["label_dist"] = {lbl: labels_true.count(lbl) for lbl in LABELS}

    R["roberta"] = {
        "macro_f1": round(f1_score(labels_true, roberta_preds, labels=LABELS, average="macro", zero_division=0), 4),
        "report": classification_report(labels_true, roberta_preds, labels=LABELS, output_dict=True),
    }
    R["finbert"] = {
        "macro_f1": round(f1_score(labels_true, finbert_preds, labels=LABELS, average="macro", zero_division=0), 4),
        "report": classification_report(labels_true, finbert_preds, labels=LABELS, output_dict=True),
    }

    for key, thr in (("hybrid_t090", 0.90), ("hybrid_t080", 0.80)):
        recs = R["hybrid_records_t090"] if key == "hybrid_t090" else R["hybrid_records_t080"]
        hybrid_preds = [r["hybrid_label"] for r in recs]
        easy = [r for r in recs if r["hybrid_source"] == "finbert"]
        hard = [r for r in recs if r["hybrid_source"] == "llm"]

        def macro_f1_of(sub, pred_key):
            if not sub:
                return 0.0
            return round(f1_score([r["label"] for r in sub], [r[pred_key] for r in sub],
                                   labels=LABELS, average="macro", zero_division=0), 4)

        R[key] = {
            "macro_f1": round(f1_score(labels_true, hybrid_preds, labels=LABELS, average="macro", zero_division=0), 4),
            "report": classification_report(labels_true, hybrid_preds, labels=LABELS, output_dict=True),
            "llm_calls": len(hard),
            "finbert_calls": len(easy),
            "f1_finbert_on_easy": macro_f1_of(easy, "hybrid_label"),
            "f1_llm_on_hard": macro_f1_of(hard, "hybrid_label"),
            "f1_finbert_on_hard": macro_f1_of(hard, "hybrid_finbert_label"),
        }

    R.pop("_roberta_preds", None)
    R.pop("_finbert_preds", None)

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False)

    print(f"\nActualizado a n={R['n']}. Guardado en {RESULTS_PATH}")
    print(f"  RoBERTa Macro-F1: {R['roberta']['macro_f1']}")
    print(f"  FinBERT Macro-F1: {R['finbert']['macro_f1']}")
    print(f"  Híbrido (t=0.90) Macro-F1: {R['hybrid_t090']['macro_f1']}")
    print(f"  Híbrido (t=0.80) Macro-F1: {R['hybrid_t080']['macro_f1']}")
    print("\n  NOTA: 'sweep' quedó sin actualizar (n=99) — ver docstring.")


if __name__ == "__main__":
    main()
