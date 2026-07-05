"""
Evaluación de precisión del NER sobre las 100 oraciones del gold standard
de sentimiento (dataset/gold_standard_sentiment.json).

No mide recall: esa muestra fue construida filtrando noticias donde el NER
ya había detectado al menos una ORG (ver create_gold_standard.py), por lo
que está sesgada a favor del modelo y subestimaría los falsos negativos.
Esta limitación se declara en el informe.

Flujo:
  1. python ner_precision.py build   -> genera dataset/ner_precision_annotation.json
     con cada mención única de ORG por oración y "correct": null para anotar.
     Los artefactos de subtoken ("##...") se marcan automáticamente como
     correct=false, con nota, porque son errores objetivos de fusión de
     tokens y no requieren juicio humano.
  2. Completar manualmente el campo "correct" (true/false) del resto.
  3. python ner_precision.py eval    -> calcula precisión (TP / (TP+FP)).
"""
import json
import os
import sys

GOLD_SENTIMENT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "dataset", "gold_standard_sentiment.json"
)
ANNOTATION_PATH = os.path.join(
    os.path.dirname(__file__), "..", "dataset", "ner_precision_annotation.json"
)


def build_annotation_template(
    gold_path=GOLD_SENTIMENT_PATH, output_path=ANNOTATION_PATH
):
    if os.path.exists(output_path):
        print(f"Ya existe {output_path}. No se sobreescribe.")
        return

    with open(gold_path, encoding="utf-8") as f:
        gold = json.load(f)

    records = []
    for r in gold:
        seen = []
        for mention in r["all_orgs"]:
            if mention in seen:
                continue
            seen.append(mention)
            if "##" in mention:
                entry = {
                    "mention": mention,
                    "correct": False,
                    "note": "artefacto de subtoken (fusión incompleta) — auto-marcado",
                }
            else:
                entry = {"mention": mention, "correct": None}
            records.append({"text": r["text"], **entry})

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    n_auto = sum(1 for r in records if r["correct"] is False and "note" in r)
    n_pending = sum(1 for r in records if r["correct"] is None)
    print(f"Plantilla guardada en {output_path}")
    print(f"Total menciones únicas: {len(records)}")
    print(f"  Auto-marcadas como incorrectas (subtoken): {n_auto}")
    print(f"  Pendientes de anotar manualmente: {n_pending}")
    print('\nPara cada mención pendiente, completar "correct": true o false.')
    print('true  = la entidad está bien delimitada Y es efectivamente una organización.')
    print('false = está mal delimitada (nombre cortado/fusionado) o no es una ORG (ej. persona, lugar).')


def evaluate_precision(annotation_path=ANNOTATION_PATH):
    if not os.path.exists(annotation_path):
        raise FileNotFoundError(
            f"No existe {annotation_path}. Corré primero: python ner_precision.py build"
        )

    with open(annotation_path, encoding="utf-8") as f:
        records = json.load(f)

    pending = [r for r in records if r["correct"] is None]
    if pending:
        print(f"Atención: {len(pending)}/{len(records)} menciones sin anotar todavía.")
        print("La precisión se calcula solo sobre las anotadas.")

    annotated = [r for r in records if r["correct"] is not None]
    tp = sum(1 for r in annotated if bool(r["correct"]))
    fp = sum(1 for r in annotated if not bool(r["correct"]))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    print(f"\n[NER precisión] TP={tp}  FP={fp}  Precisión={precision:.3f}  (n_anotado={len(annotated)}/{len(records)})")
    return {"tp": tp, "fp": fp, "precision": round(precision, 4), "n_annotated": len(annotated), "n_total": len(records)}


if __name__ == "__main__":
    default_action = "eval" if os.path.exists(ANNOTATION_PATH) else "build"
    action = sys.argv[1] if len(sys.argv) > 1 else default_action
    if action == "build":
        build_annotation_template()
    elif action == "eval":
        evaluate_precision()
    else:
        print("Uso: python ner_precision.py [build|eval]")
