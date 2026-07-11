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
AG News → Limpieza + filtro publinotas → NER (ORG) → Sentiment por entidad/oración
```

1. **Carga y limpieza** (`load_data.py`) — normalización de texto, filtro de publinotas/contenido patrocinado
2. **NER** (`ner.py`) — extracción de entidades ORG con `dslim/bert-base-NER` (fine-tuneado sobre CoNLL-2003)
3. **Sentiment** (`sentiment.py`) — RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`) y FinBERT (`ProsusAI/finbert`); comparación de modelos
4. **Sistema híbrido** (`hybrid_agent.py`) — FinBERT decide directo si supera un umbral de confianza; si no, delega a un agente LLM (`claude-haiku-4-5`) que recibe la oración y la entidad y devuelve clasificación + razonamiento
5. **Evaluación**:
   - `ner_precision.py` — precisión del NER (ver abajo)
   - `evaluate.py` — Macro-F1 de RoBERTa / FinBERT / híbrido sobre el gold standard de sentimiento

## Evaluación

### NER — `ner_precision.py`

El NER se evalúa aparte del resto porque usa un criterio de anotación distinto (correcto/incorrecto por mención, no una etiqueta de sentimiento).

- **Métrica**: solo **precisión** (no recall). El gold standard de sentimiento (`dataset/gold_standard_sentiment.json`) fue construido filtrando noticias donde el NER *ya había detectado* al menos una ORG (ver `create_gold_standard.py`), por lo que la muestra está sesgada a favor del modelo — calcular recall sobre ella sobreestimaría el desempeño real. Esta es una limitación declarada, no una omisión.
- **Criterio de anotación**: una mención cuenta como correcta si identifica una entidad real relevante para atribuir sentimiento (incluye personas si actúan como inversoras/ejecutivas), sin penalizar variantes de superficie (ej. "S P" por "S&P"). Cuenta como incorrecta si el span está mal delimitado (nombre cortado/fusionado) o no corresponde a ninguna entidad real.
- **Flujo**:
  ```bash
  python src/ner_precision.py build   # genera dataset/ner_precision_annotation.json (menciones únicas, correct=null)
  # completar manualmente el campo "correct": true/false de cada mención
  python src/ner_precision.py eval    # calcula precisión (TP / (TP+FP))
  ```
- **Resultado obtenido**: Precisión ≈ 0.60 sobre 301 menciones anotadas — sensiblemente más bajo que el desempeño típico reportado para este modelo sobre CoNLL-2003 (su dominio de entrenamiento: texto de agencia bien formado), lo que sugiere degradación de dominio sobre los titulares telegráficos y con ruido tipográfico de AG News.
- **Alternativa no elegida**: asumir sin evaluación propia el desempeño reportado por Nasar et al. (2024) sobre CoNLL-2003. Se optó por evaluar empíricamente porque el gold standard de sentimiento ya estaba anotado y el costo marginal de agregar la marca de correcto/incorrecto era bajo.

### Sentiment — `evaluate.py`
- Comparación **RoBERTa vs. FinBERT vs. sistema híbrido** por Macro-F1 sobre el gold standard de 100 noticias con etiqueta manual (positive / neutral / negative), evaluando el sentimiento hacia la entidad principal de cada oración.
- El umbral de confianza del sistema híbrido se elige empíricamente: `hybrid_agent.sweep_thresholds()` barre 0.50–1.00 y reporta Macro-F1 y tasa de derivación al LLM por cada valor.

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
from src.ner import build_ner_pipeline, run_ner
from src.sentiment import run_sentiment, compare_models

df = load_data("train")                      # carga + filtra publinotas
ner_pipe = build_ner_pipeline()
df = run_ner(df.head(500), ner_pipe)         # extrae ORGs
df = run_sentiment(df)                       # FinBERT + RoBERTa
compare_models(df)                           # reporte de acuerdo
```

### Generar y anotar el gold standard de sentimiento

```bash
python src/create_gold_standard.py           # → dataset/gold_standard_sentiment.json (100 oraciones con ORG detectada)
```

Completar manualmente el campo `"label"` (positive / neutral / negative) de cada registro. Luego:

```bash
python src/ner_precision.py build            # plantilla para anotar precisión del NER (ver sección Evaluación)
python src/ner_precision.py eval

python src/evaluate.py                       # Macro-F1 RoBERTa / FinBERT / híbrido
```
