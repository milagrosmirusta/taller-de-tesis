---
name: TTI Tesis - Brand Monitoring Pipeline
description: Estado del proyecto y feedback del docente aplicado al repo
type: project
---

Proyecto de Taller de Tesis I 2026. Pipeline NLP para monitoreo de marcas sobre AG News.

Feedback del docente aplicado (abril 2026):
- Agregar evaluación con gold standard anotado manualmente (NER: P/R/F1; Sentiment: Macro-F1)
- Comparar dos modelos de sentiment: RoBERTa vs VADER
- Filtrar publinotas/contenido patrocinado en el preprocesamiento (sesgo en sentimiento)

**Why:** "Construir el pipeline" no es aporte suficiente; se necesita una capa de evaluación que demuestre que el sistema funciona.

**How to apply:** Cualquier cambio futuro al pipeline debe mantener la evaluación contra gold standard como requisito central. El gold standard (100 noticias) todavía debe ser anotado manualmente por Milagros.
