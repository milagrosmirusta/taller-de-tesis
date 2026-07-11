---
name: proyecto-estado
description: Estado actual del proyecto TTI — qué está hecho, qué falta, roadmap post-entrega-2
metadata:
  type: project
---

Proyecto de tesis: sistema NLP para análisis de cobertura mediática de marcas.
Dataset: AG News, categoría Business (29.931 noticias tras filtrar publinotas).

**Estado (post-entrega 2, mayo 2026):**
- EDA completo (figuras guardadas en dataset/)
- NER implementado: dslim/bert-base-NER → src/ner.py
- Sentiment FinBERT + RoBERTa implementado: src/sentiment.py
- Sistema híbrido FinBERT+Claude implementado: src/hybrid_agent.py
- Gold standard template generado: dataset/gold_standard_sentiment.json (100 oraciones con ORG entities, label vacío)

**TAREA BLOQUEANTE:** Anotar manualmente el gold standard (dataset/gold_standard_sentiment.json)
- Abrir el archivo JSON y completar el campo "label" de cada registro
- Valores: positive / neutral / negative
- Evaluar sentimiento de la oración hacia la entidad específica indicada en "entity"

**Feedback de la profesora (entrega 2):**
- Simplificar a 3 objetivos (quitar publinotas como objetivo → queda en discusión)
- Precisar el sistema híbrido: qué % de casos se derivan al LLM y cómo se elige el umbral

**Respuesta metodológica al feedback:**
- El umbral se elige empíricamente: sweep_thresholds() en hybrid_agent.py barre
  0.50/0.60/0.70/0.80/0.90/1.00 y reporta Macro-F1 + LLM rate por cada uno
- El umbral óptimo se selecciona del sweep y se justifica con datos

**Modelo del agente:** claude-haiku-4-5-20251001 (via ANTHROPIC_API_KEY)

**Para correr la evaluación completa (una vez anotado el gold standard):**
  cd src && python evaluate.py

**Why:** La profesora pidió más precisión sobre el sistema híbrido. El sweep empírico
responde directamente las preguntas sobre porcentaje de derivación y selección de umbral.

**How to apply:** Al retomar el trabajo, lo primero es verificar si el gold standard
ya fue anotado (label != ""). Si sí, correr evaluate.py. Si no, es la tarea pendiente.
