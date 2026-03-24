# Brand Monitoring con NER + Sentiment Analysis

Taller de Tesis I —  2026

## Dataset
AG News (Business y Sci/Tech) — 60k noticias

## Pipeline
1. Limpieza de texto
2. NER con `dslim/bert-base-NER`
3. Sentiment Analysis por oración

## Setup
pip install -r requirements.txt
python -m spacy download en_core_web_sm