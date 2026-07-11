# Análisis automático de la cobertura mediática de marcas

NER + clasificación de sentimiento sobre titulares y copetes de noticias digitales.

Taller de Tesis I — Entrega IV — 2026 — Irusta, Milagros

## Objetivo

Construir y evaluar un pipeline de NLP para analizar cómo son mencionadas y con qué tono las organizaciones en noticias de negocios, combinando reconocimiento de entidades nombradas (NER) y clasificación de sentimiento a nivel de oración.

La pregunta central: ¿un modelo de sentimiento especializado en dominio financiero (FinBERT) supera a uno de propósito general (RoBERTa), y puede un sistema híbrido que delega los casos de baja confianza a un agente LLM mejorar aún más el resultado?

## Resultados principales

| Sistema | Macro-F1 | % derivado al LLM |
|---|---|---|
| RoBERTa (línea de base) | 0,5429 | — |
| FinBERT | 0,5491 | — |
| **Híbrido (τ = 0,80, canónico)** | **0,6021** | **26,3 %** |
| Híbrido (τ = 0,90, referencia) | 0,6229 | 48,5 % |

- FinBERT no supera de forma sustancial a RoBERTa (Δ = +0,0062); ambos cometen errores complementarios (RoBERTa sobre-predice neutro, FinBERT lo sub-predice).
- El sistema híbrido sí aporta una mejora consistente (+9,7 % de Macro-F1 sobre FinBERT) derivando solo el 26,3 % de los casos al agente.
- Ninguna de las dos comparaciones alcanza significancia estadística con el test de McNemar sobre el gold standard actual (RoBERTa vs. FinBERT: p = 0,4996; FinBERT vs. híbrido: p = 0,2266) — los resultados deben leerse como evidencia direccional, no concluyente, dado el tamaño muestral (n = 100).
- Precisión del NER (`dslim/bert-base-NER`) sobre las 301 menciones ORG detectadas en el gold standard: 0,605 — sensiblemente menor a lo reportado sobre su corpus de entrenamiento (CoNLL-2003), consistente con la degradación de dominio esperable sobre titulares cortos y con ruido tipográfico.

El detalle completo (matrices de confusión, análisis cualitativo de errores, limitaciones) está en el informe de la Entrega IV.

## Dataset

[AG News](https://arxiv.org/abs/1509.01626), categoría **Business** — 30.000 noticias de entrenamiento, 1.900 de test. Cada registro trae solo título (`Title`) y copete (`Description`), no la noticia completa.

- Tras filtrar publinotas (comunicados de prensa / wire services detectados heurísticamente): **29.931 noticias**.
- Gold standard de evaluación: **100 oraciones** anotadas manualmente (sentimiento hacia la organización detectada por el NER), construido a partir de oraciones donde el NER ya había detectado al menos una entidad `ORG`.
- Limitación declarada: posible solapamiento temporal entre AG News (2004–2005) y Financial PhraseBank (datos de entrenamiento de FinBERT), lo que podría inflar artificialmente el desempeño de FinBERT.

## Pipeline

```
AG News (Business) → filtro de publinotas → NER (ORG) → sentimiento por oración/entidad
```

1. **Carga y limpieza** (`src/load_data.py`) — normalización de texto y filtro de publinotas.
2. **NER** (`src/ner.py`) — `dslim/bert-base-NER` (fine-tuneado sobre CoNLL-2003) para detectar menciones `ORG`.
3. **Sentimiento**, tres sistemas comparados sobre el gold standard (`src/sentiment.py`, `src/hybrid_agent.py`):
   - **RoBERTa** (`cardiffnlp/twitter-roberta-base-sentiment-latest`) — línea de base genérica.
   - **FinBERT** (`ProsusAI/finbert`) — especializado en dominio financiero (Financial PhraseBank).
   - **Híbrido** — FinBERT clasifica directo si su confianza supera un umbral τ; por debajo del umbral, delega la oración y la entidad detectada a un agente LLM (`claude-haiku-4-5`, temperatura 0) que devuelve clasificación + razonamiento explícito.
4. **Selección del umbral** (`src/hybrid_agent.py::sweep_thresholds`) — barrido empírico τ ∈ {0.50…1.00} sobre el gold standard, reportando Macro-F1 y tasa de derivación al LLM por punto.
5. **Evaluación** (`src/evaluate.py`, `src/ner_precision.py`, `src/mcnemar_test.py`) — Macro-F1 por sistema y test de McNemar pareado para contrastar diferencias entre sistemas.

## Estructura del repositorio

```
src/            pipeline (carga, NER, sentimiento, agente híbrido, evaluación)
notebooks/      EDA (eda.ipynb) y análisis final (analysis.ipynb, generado por src/build_notebook.py)
dataset/        datos + resultados — NO versionado en git (ver Setup)
requirements.txt
.env.example    variables de entorno necesarias (API key del agente)
```

Solo `dataset/ag_news/` (el CSV crudo de AG News, ~41 MB) está en `.gitignore` — es un dataset público, reproducible con `unzip.py` (ver Setup). El resto de `dataset/` (gold standard anotado, evaluación del NER, resultados del run canónico y figuras) sí está versionado: son artefactos irreproducibles (anotación manual, llamadas ya pagas al LLM) que respaldan los números citados en el informe.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Datos: descomprimir AG News dentro de dataset/ag_news/
python dataset/ag_news/unzip.py

# Agente LLM del sistema híbrido: copiar y completar con tu API key de Anthropic
cp .env.example .env
```

## Uso

```bash
# 1. Generar el gold standard (100 oraciones con ORG detectada, label vacío)
python src/create_gold_standard.py
# → completar manualmente el campo "label" (positive / neutral / negative)

# 2. Precisión del NER sobre el gold standard
python src/ner_precision.py build   # plantilla de anotación (correct=null)
# → completar manualmente el campo "correct": true/false
python src/ner_precision.py eval

# 3. Comparación RoBERTa / FinBERT / híbrido + sweep de umbrales
python src/evaluate.py

# 4. Test de McNemar entre sistemas
python src/mcnemar_test.py

# 5. Regenerar el notebook de análisis final con los resultados actualizados
python src/build_notebook.py
```

## Decisiones metodológicas

| Decisión | Justificación |
|---|---|
| Solo categoría Business | Mayor densidad de menciones de organizaciones comerciales; dominio consistente con FinBERT |
| Análisis a nivel de oración, no documento | Una misma noticia puede mencionar varias organizaciones con tonos opuestos |
| Filtrar publinotas | Contenido patrocinado puede sesgar el sentimiento hacia valores positivos artificiales |
| Umbral del híbrido elegido empíricamente | Evita fijar τ a priori; produce la curva completa rendimiento–costo (Macro-F1 vs. % de llamadas al LLM) |
| Gold standard manual | AG News no provee etiquetas de entidades ni de sentimiento |

## Limitaciones conocidas

- Gold standard de 100 oraciones, anotado por una sola persona (sin cálculo de concordancia inter-anotador).
- El NER se evaluó solo en precisión, no en recall (la muestra está condicionada a que ya haya detectado al menos una entidad).
- El corpus usa título + copete (≈39 palabras en mediana), no la noticia completa — limita el contexto disponible para desambiguar sentimiento.
- El filtro de publinotas es heurístico y conservador: puede no detectar contenido patrocinado sin marcadores léxicos explícitos.
- El mecanismo de fallback del híbrido no distingue si la baja confianza de FinBERT se origina en ambigüedad lingüística real o en un error de segmentación del NER (ver casos analizados en el informe).

Detalle completo de resultados, matrices de confusión y discusión en el informe de la Entrega IV.
