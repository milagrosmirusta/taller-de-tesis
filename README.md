# Brand Monitoring: NER + Sentiment Analysis

Taller de Tesis I — 2026

## Objetivo

Construir y evaluar un pipeline de procesamiento de lenguaje natural para monitoreo de marcas en noticias de negocios, combinando reconocimiento de entidades nombradas (NER) y análisis de sentimiento.

## Dataset

AG News — categoría **Business** — 30 000 noticias de entrenamiento, 1 900 de test.

**Limitaciones conocidas:**
- AG News no está diseñado específicamente para marcas; las entidades ORG son de uso general.
- No incluye etiquetas de publinotas. El filtro de contenido patrocinado es heurístico (press releases, PR Newswire, etc.).
- El gold standard de evaluación fue anotado manualmente sobre 100 noticias muestreadas aleatoriamente.

## Pipeline

```
AG News → Limpieza + filtro publinotas → NER (ORG) → Sentiment por oración
```

1. **Carga y limpieza** (`load_data.py`) — normalización de texto, filtro de publinotas/contenido patrocinado
2. **NER** (`ner.py`) — extracción de entidades ORG con `dslim/bert-base-NER`
3. **Sentiment** (`sentiment.py`) — análisis con RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`) y VADER; comparación de modelos
4. **Evaluación** (`evaluate.py`) — precisión/recall/F1 sobre gold standards anotados manualmente

## Evaluación

### NER
- Métrica: Precisión, Recall, F1 a nivel entidad sobre gold standard de 100 noticias anotadas manualmente.

### Sentiment
- Comparación **FinBERT vs. RoBERTa** por Macro-F1 sobre gold standard de 100 noticias con etiqueta manual (positive / neutral / negative).
- Adicionalmente se reporta la tasa de acuerdo inter-modelo como proxy de consistencia.

## Decisiones metodológicas

| Decisión | Justificación |
|---|---|
| Solo categoría Business | Dominio relevante para análisis de marca; Sci/Tech introduce ruido temático |
| Filtrar publinotas | Contenido patrocinado tiene sentimiento artificialmente positivo hacia marcas, sesgando el análisis |
| FinBERT vs. RoBERTa | Permite evaluar si el pre-entrenamiento en texto financiero mejora el rendimiento sobre noticias de negocios |
| Gold standard manual | AG News no provee etiquetas de entidades ni sentimiento; la evaluación sin anotación propia no es posible |

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Uso

```python
from src.load_data import load_data
from src.ner import build_ner_pipeline, run_ner, create_gold_standard_template
from src.sentiment import run_sentiment, compare_models

df = load_data("train")                      # carga + filtra publinotas
ner_pipe = build_ner_pipeline()
df = run_ner(df.head(500), ner_pipe)         # extrae ORGs
df = run_sentiment(df)                       # VADER + RoBERTa
compare_models(df)                           # reporte de acuerdo
```

### Generar plantillas de gold standard para anotación manual

```python
from src.ner import create_gold_standard_template
from src.evaluate import create_sentiment_gold_template

create_gold_standard_template(df, n=100)     # → dataset/gold_standard.json
create_sentiment_gold_template(df, n=100)    # → dataset/gold_standard_sentiment.json
```

Completar los campos `"orgs"` y `"label"` respectivamente, luego correr:

```bash
python src/evaluate.py
```
