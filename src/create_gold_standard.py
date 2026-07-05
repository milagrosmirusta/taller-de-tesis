"""
Genera la plantilla JSON del gold standard de sentimiento.

El gold standard contiene oraciones donde NER detectó al menos una entidad ORG.
Cada registro tiene un campo 'label' vacío para anotación manual
(completar con: positive / neutral / negative).

Uso:
    python create_gold_standard.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from load_data import load_data
from ner import build_ner_pipeline, extract_orgs

OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "dataset", "gold_standard_sentiment.json"
)

N_SAMPLE = 100
RANDOM_STATE = 42


def generate_template(n=N_SAMPLE, output_path=OUTPUT_PATH):
    if os.path.exists(output_path):
        with open(output_path, encoding="utf-8") as f:
            existing = json.load(f)
        annotated = sum(1 for r in existing if r.get("label"))
        print(
            f"Ya existe gold standard en {output_path} "
            f"({annotated}/{len(existing)} anotados). No se sobreescribe."
        )
        return existing

    print("Cargando datos...")
    df = load_data("train")

    print("Cargando modelo NER...")
    ner_pipe = build_ner_pipeline()

    # Tomar muestra aleatoria y quedarse con las que tienen ORG entities
    sample = df.sample(n=min(2000, len(df)), random_state=RANDOM_STATE)
    print(f"Corriendo NER sobre {len(sample)} noticias para filtrar las que tienen ORGs...")

    records = []
    for _, row in sample.iterrows():
        text = row["text_clean"]
        orgs = extract_orgs(text, ner_pipe)
        if orgs:
            records.append({
                "text": text,
                "entity": orgs[0],       # entidad principal para el agente
                "all_orgs": orgs,         # todas las entidades detectadas
                "label": "",             # COMPLETAR: positive / neutral / negative
            })
        if len(records) >= n:
            break

    if len(records) < n:
        print(f"Advertencia: solo se encontraron {len(records)} noticias con entidades ORG.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\nPlantilla guardada en {output_path}")
    print(f"Total de registros: {len(records)}")
    print("\nPróximo paso: abrí el archivo y completá el campo 'label' de cada registro.")
    print("Valores válidos: positive / neutral / negative")
    print("\nEjemplo de registro:")
    if records:
        print(json.dumps(records[0], indent=2, ensure_ascii=False))

    return records


if __name__ == "__main__":
    generate_template()
