"""
Genera notebooks/analysis.ipynb con la presentación completa del análisis.
Correr desde la raíz del proyecto: venv/bin/python src/build_notebook.py
"""
import nbformat as nbf
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT_PATH = os.path.join(ROOT, "notebooks", "analysis.ipynb")
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))


def code(source):
    cells.append(nbf.v4.new_code_cell(source))


# --------------------------------------------------------------------------
# Portada
# --------------------------------------------------------------------------
md("""\
# Análisis de Cobertura Mediática de Marcas mediante NLP
## Comparación de RoBERTa, FinBERT y Sistema Híbrido FinBERT + Agente LLM

**Irusta, Milagros** — Taller de Tesis I, 2026

---

Este notebook presenta la evaluación comparativa de tres enfoques de clasificación de sentimiento
sobre noticias de negocios del corpus AG News (categoría *Business*, 29.931 artículos).

| Sistema | Descripción |
|---------|-------------|
| **RoBERTa** | `cardiffnlp/twitter-roberta-base-sentiment-latest` — línea de base genérica |
| **FinBERT** | `ProsusAI/finbert` — especializado en dominio financiero |
| **Híbrido** | FinBERT clasifica casos de alta confianza; Claude Haiku maneja los ambiguos |

La evaluación usa un **gold standard de 100 oraciones** anotadas manualmente,
métricas: Macro-F1 sobre tres clases (positivo / neutro / negativo).

> **Nota metodológica:** Los resultados del sistema híbrido se obtuvieron con `temperature=0`
> en las llamadas al agente para maximizar reproducibilidad.
""")

# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------
md("## Configuración")

code("""\
import sys, os, json, warnings
sys.path.insert(0, '../src')
warnings.filterwarnings('ignore')

from dotenv import load_dotenv
load_dotenv('../.env')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, f1_score

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'figure.dpi': 120,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

GOLD_PATH    = '../dataset/gold_standard_sentiment.json'
RESULTS_PATH = '../dataset/results/evaluation_results.json'
FIGS_PATH    = '../dataset/'
MODEL_COLORS = ['#3498db', '#e67e22', '#8e44ad']
COLORS       = {'positive': '#2ecc71', 'neutral': '#95a5a6', 'negative': '#e74c3c'}

# Cargar resultados pre-computados (temperatura=0, un solo run canónico)
with open(RESULTS_PATH) as f:
    R = json.load(f)

with open(GOLD_PATH) as f:
    gold = [r for r in json.load(f) if r.get('label') in ('positive','neutral','negative')]

labels_true = [r['label'] for r in gold]

# Helper para imprimir classification report
def print_report(report_dict, model_name):
    print(f"=== {model_name} ===")
    print(f"{'':12s} {'precision':>10} {'recall':>8} {'f1-score':>10} {'support':>9}")
    for cls in ['positive', 'neutral', 'negative']:
        r = report_dict[cls]
        print(f"  {cls:<10s} {r['precision']:>10.2f} {r['recall']:>8.2f} "
              f"{r['f1-score']:>10.2f} {int(r['support']):>9}")
    r = report_dict['macro avg']
    print(f"  {'macro avg':<10s} {r['precision']:>10.2f} {r['recall']:>8.2f} "
          f"{r['f1-score']:>10.2f} {int(r['support']):>9}")
    print(f"  {'accuracy':<10s} {'':>19} {report_dict['accuracy']:>10.2f} "
          f"{int(report_dict['macro avg']['support']):>9}")
    print()

print(f"Cargado. Gold standard: {R['n']} registros | "
      f"Modelos evaluados: RoBERTa, FinBERT, Híbrido")
""")

# --------------------------------------------------------------------------
# Gold Standard
# --------------------------------------------------------------------------
md("""\
## 1. Gold Standard

El gold standard consiste en **100 oraciones** del corpus Business de AG News
donde `dslim/bert-base-NER` detectó al menos una entidad ORG.
Cada oración fue anotada manualmente con el sentimiento hacia la organización identificada.
""")

code("""\
dist  = R['label_dist']
total = R['n']

print(f"{'Clase':<12} {'N':>4}  {'%':>6}")
print("-" * 25)
for cls in ['positive', 'neutral', 'negative']:
    print(f"{cls:<12} {dist[cls]:>4}  {dist[cls]/total*100:>5.1f}%")

fig, ax = plt.subplots(figsize=(5, 3.5))
bars = ax.bar(dist.keys(), dist.values(),
              color=[COLORS[k] for k in dist.keys()], width=0.5, edgecolor='white')
for bar, (k, v) in zip(bars, dist.items()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{v} ({v/total*100:.0f}%)', ha='center', va='bottom', fontsize=10)
ax.set_ylabel('Oraciones')
ax.set_title(f'Distribución del gold standard (n={total})')
ax.set_ylim(0, max(dist.values()) * 1.2)
plt.tight_layout()
plt.show()
""")

# --------------------------------------------------------------------------
# Modelos base
# --------------------------------------------------------------------------
md("""\
## 2. Modelos Base: RoBERTa y FinBERT

Se evalúan los dos clasificadores directos sobre el gold standard.
""")

code("""\
fb_f1 = R['finbert']['macro_f1']
rb_f1 = R['roberta']['macro_f1']

print(f"{'Modelo':<10} {'Macro-F1':>10}")
print("-" * 22)
print(f"{'RoBERTa':<10} {rb_f1:>10.4f}")
print(f"{'FinBERT':<10} {fb_f1:>10.4f}")
print(f"{'Δ (FB-RB)':<10} {fb_f1 - rb_f1:>+10.4f}")
""")

code("""\
print_report(R['roberta']['report'], 'RoBERTa')
print_report(R['finbert']['report'], 'FinBERT')
""")

md("""\
**Observación:** FinBERT apenas supera a RoBERTa. La especialización en dominio financiero
aporta una mejora marginal en este corpus, posiblemente por la brevedad de los textos
(mediana 39 palabras) y el vocabulario relativamente directo de AG News.
""")

# --------------------------------------------------------------------------
# Sistema Híbrido - sweep
# --------------------------------------------------------------------------
md("""\
## 3. Sistema Híbrido — Selección Empírica del Umbral

El sistema híbrido opera así:
1. **FinBERT** clasifica la oración y devuelve un score de confianza (0–1).
2. Si confianza ≥ **umbral** → predicción de FinBERT directa.
3. Si confianza < umbral → el texto se delega al **agente Claude Haiku**, que recibe la oración
   y la entidad detectada, y produce una clasificación con razonamiento explícito.

El umbral óptimo se determina **empíricamente** mediante un sweep sobre el gold standard,
evaluando Macro-F1 y tasa de derivación al LLM en cada punto.
""")

code("""\
df_sweep = pd.DataFrame(R['sweep'])
df_sweep['llm_rate_pct'] = (df_sweep['llm_rate'] * 100).round(1)

# Mejor punto del sweep
best_sweep = df_sweep.loc[df_sweep['macro_f1'].idxmax()]

print(f"{'Umbral':>8} {'Macro-F1':>10} {'% LLM':>8} {'Llamadas LLM':>14}")
print("-" * 46)
for _, row in df_sweep.iterrows():
    marker = " ← óptimo" if row['threshold'] == best_sweep['threshold'] else ""
    print(f"{row['threshold']:>8.2f} {row['macro_f1']:>10.4f} "
          f"{row['llm_rate_pct']:>7.1f}% {int(row['llm_calls']):>6}/{R['n']}{marker}")

print(f"\\nUmbral óptimo del sweep: t={best_sweep['threshold']} "
      f"(Macro-F1={best_sweep['macro_f1']}, LLM rate={best_sweep['llm_rate_pct']:.1f}%)")
print(f"Hybrid t=0.80 (run canónico): Macro-F1={R['hybrid_t080']['macro_f1']}")
""")

code("""\
# --- Figura 1: Sweep de umbrales ---
fig, ax1 = plt.subplots(figsize=(7, 4))

thresholds = df_sweep['threshold'].values
f1_vals    = df_sweep['macro_f1'].values
llm_rates  = (df_sweep['llm_rate'] * 100).values

color_f1  = '#8e44ad'
color_llm = '#e67e22'

ax1.plot(thresholds, f1_vals, color=color_f1, marker='o',
         linewidth=2, markersize=6, label='Macro-F1 (eje izq.)')
ax1.set_xlabel('Umbral de confianza de FinBERT')
ax1.set_ylabel('Macro-F1', color=color_f1)
ax1.tick_params(axis='y', labelcolor=color_f1)
ax1.set_ylim(0.50, 0.70)
ax1.set_xticks(thresholds)

ax2 = ax1.twinx()
ax2.plot(thresholds, llm_rates, color=color_llm, marker='s',
         linewidth=2, linestyle='--', markersize=6, label='% casos al LLM (eje der.)')
ax2.set_ylabel('Casos derivados al LLM (%)', color=color_llm)
ax2.tick_params(axis='y', labelcolor=color_llm)
ax2.set_ylim(0, 115)

# Marcar umbral canónico (t=0.80) y el óptimo del sweep
best_t    = best_sweep['threshold']
best_f1   = best_sweep['macro_f1']
canon_f1  = R['hybrid_t080']['macro_f1']

ax1.axvline(0.80, color='gray', linestyle=':', linewidth=1)
ax1.scatter([0.80], [canon_f1], color=color_f1, s=80, zorder=5)
ax1.annotate(
    f'canónico\\nt=0.80\\nF1={canon_f1:.4f}',
    xy=(0.80, canon_f1), xytext=(0.60, canon_f1 + 0.025),
    arrowprops=dict(arrowstyle='->', color='gray'), fontsize=8.5, color='gray'
)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)
ax1.set_title('Sweep de umbrales: Macro-F1 vs. tasa de derivación al LLM')
fig.tight_layout()
plt.savefig(f'{FIGS_PATH}fig_sweep_threshold.png')
plt.show()
print(f"Figura guardada en {FIGS_PATH}fig_sweep_threshold.png")
""")

md("""\
**Interpretación:**

- A mayor umbral, más casos se delegan al LLM y el Macro-F1 aumenta.
- El **run canónico con t=0.80** es el umbral reportado: equilibra rendimiento y
  costo computacional (26.3% de llamadas al LLM vs. 100% si se usara solo Claude).
- FinBERT con confianza ≥0.80 clasifica los casos "fáciles" con alta fiabilidad;
  el LLM se reserva para los casos donde FinBERT es incierto.
""")

# --------------------------------------------------------------------------
# Demo interactivo
# --------------------------------------------------------------------------
md("""\
## 4. Demo del Sistema Híbrido

Esta celda llama al agente **en vivo**. Modificá `THRESHOLD` para ver qué casos se delegan
y cómo razona Claude sobre cada uno.

> **Nota:** Esta es la única sección que hace llamadas a la API en tiempo de ejecución.
> Los resultados del paper provienen del run canónico (sección 5).
""")

code("""\
import anthropic
from hybrid_agent import build_finbert_pipeline as build_fb_all, _finbert_predict, _call_llm_agent

# ===================================================
# Modificar para experimentar
THRESHOLD   = 0.80
N_EXAMPLES  = 3
# ===================================================

client           = anthropic.Anthropic()
finbert_pipe_all = build_fb_all()

print("Calculando confianzas FinBERT...")
fb_confs = [_finbert_predict(r['text'], finbert_pipe_all) for r in gold]

low_conf_idx = [i for i, (_, conf) in enumerate(fb_confs) if conf < THRESHOLD]
high_conf_n  = len(gold) - len(low_conf_idx)

print(f"\\nUmbral: {THRESHOLD}")
print(f"Casos para FinBERT : {high_conf_n}/{len(gold)} ({high_conf_n/len(gold):.1%})")
print(f"Casos para el LLM  : {len(low_conf_idx)}/{len(gold)} ({len(low_conf_idx)/len(gold):.1%})")
print()

print("=" * 72)
for i in low_conf_idx[:N_EXAMPLES]:
    rec                 = gold[i]
    fb_label, fb_conf   = fb_confs[i]
    result              = _call_llm_agent(rec['text'], rec['entity'], client)
    correct_marker      = "✓" if result['label'] == rec['label'] else "✗"

    print(f"Entidad detectada : {rec['entity']}")
    print(f"Texto             : {rec['text'][:110]}{'...' if len(rec['text'])>110 else ''}")
    print(f"Label real        : {rec['label']}")
    print(f"FinBERT           : {fb_label} ({fb_conf:.1%} confianza) → DELEGADO")
    print(f"Claude dice       : {result['label']}  {correct_marker}")
    print(f"Razonamiento      : {result['reasoning']}")
    print("=" * 72)
""")

# --------------------------------------------------------------------------
# Resultados finales — desde JSON pre-computado
# --------------------------------------------------------------------------
md("""\
## 5. Resultados Finales

Comparación de los tres sistemas sobre el gold standard (n=100).
**Todos los números provienen del run canónico** (temperatura=0, guardado en
`dataset/results/evaluation_results.json`).
""")

code("""\
h = R['hybrid_t080']

print_report(h['report'], 'Híbrido FinBERT+LLM (t=0.80)')

print("=== Breakdown ===")
print(f"  FinBERT (confianza ≥0.80) : {h['finbert_calls']:>3}/{R['n']}  →  "
      f"Macro-F1 = {h['f1_finbert_on_easy']:.4f}")
print(f"  LLM    (confianza  <0.80) : {h['llm_calls']:>3}/{R['n']}  →  "
      f"Macro-F1 = {h['f1_llm_on_hard']:.4f}")
print(f"  FinBERT solo en esos {h['llm_calls']} casos: Macro-F1 = {h['f1_finbert_on_hard']:.4f}")
print(f"\\n  Mejora LLM sobre FinBERT en casos ambiguos: "
      f"+{h['f1_llm_on_hard'] - h['f1_finbert_on_hard']:.4f}")
""")

code("""\
# --- Figura 2: comparación de modelos ---
rb_f1  = R['roberta']['macro_f1']
fb_f1  = R['finbert']['macro_f1']
hyb_f1 = R['hybrid_t080']['macro_f1']

models    = ['RoBERTa', 'FinBERT', 'Híbrido\\n(t=0.80)']
macro_f1s = [rb_f1, fb_f1, hyb_f1]
classes   = ['positive', 'neutral', 'negative']
reports   = [R['roberta']['report'], R['finbert']['report'], R['hybrid_t080']['report']]

fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 4.5))

# Panel izquierdo: Macro-F1
bars = ax_left.bar(models, macro_f1s, color=MODEL_COLORS, width=0.5, edgecolor='white')
ax_left.axhline(rb_f1, color='gray', linestyle=':', linewidth=1, alpha=0.6)
for bar, val in zip(bars, macro_f1s):
    ax_left.text(bar.get_x() + bar.get_width()/2, val + 0.004,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax_left.set_ylabel('Macro-F1')
ax_left.set_title('Macro-F1 por sistema')
y_max = max(macro_f1s) * 1.12
ax_left.set_ylim(0.45, y_max)
ax_left.set_yticks(np.arange(0.45, y_max, 0.05))

# Panel derecho: F1 por clase
x     = np.arange(len(classes))
width = 0.25
for i, (model_name, report, color) in enumerate(zip(models, reports, MODEL_COLORS)):
    f1_per_class = [report[cls]['f1-score'] for cls in classes]
    ax_right.bar(x + (i-1)*width, f1_per_class, width,
                 label=model_name.replace('\\n', ' '), color=color, edgecolor='white', alpha=0.9)
ax_right.set_xticks(x)
ax_right.set_xticklabels(['Positivo', 'Neutro', 'Negativo'])
ax_right.set_ylabel('F1-score')
ax_right.set_title('F1 por clase')
ax_right.set_ylim(0, 1.0)
ax_right.legend(fontsize=9)

fig.suptitle('Comparación de sistemas de clasificación de sentimiento (gold standard, n=100)',
             fontsize=12, y=1.01)
plt.tight_layout()
plt.savefig(f'{FIGS_PATH}fig_model_comparison.png')
plt.show()
print(f"Figura guardada en {FIGS_PATH}fig_model_comparison.png")
""")

# --------------------------------------------------------------------------
# Tablas LaTeX
# --------------------------------------------------------------------------
md("## 6. Tablas LaTeX para el paper")

code(r"""\
rb_f1  = R['roberta']['macro_f1']
fb_f1  = R['finbert']['macro_f1']
hyb_f1 = R['hybrid_t080']['macro_f1']
h      = R['hybrid_t080']

sweep_t080 = next(r for r in R['sweep'] if r['threshold'] == 0.80)
sweep_t090 = next(r for r in R['sweep'] if r['threshold'] == 0.90)

print("% ========= Tabla 1: Macro-F1 comparativo =========")
print(r"\begin{table}[h]")
print(r"\centering")
print(r"\begin{tabular}{lcc}")
print(r"\hline")
print(r"\textbf{Sistema} & \textbf{Macro-F1} & \textbf{\% LLM} \\")
print(r"\hline")
print(f"RoBERTa (línea de base) & {rb_f1:.4f} & --- \\\\")
print(f"FinBERT & {fb_f1:.4f} & --- \\\\")
print(f"\\textbf{{Híbrido (t=0.80)}} & \\textbf{{{hyb_f1:.4f}}} & \\textbf{{{sweep_t080['llm_rate']*100:.1f}\\%}} \\\\")
print(f"Híbrido (t=0.90, ref.) & {sweep_t090['macro_f1']:.4f} & {sweep_t090['llm_rate']*100:.1f}\\% \\\\")
print(r"\hline")
print(r"\end{tabular}")
print(r"\caption{Macro-F1 de los tres sistemas sobre el gold standard (n=100).}")
print(r"\label{tab:results}")
print(r"\end{table}")
print()

print("% ========= Tabla 2: Classification report Híbrido t=0.80 =========")
print(r"\begin{table}[h]")
print(r"\centering")
print(r"\begin{tabular}{lccc}")
print(r"\hline")
print(r"\textbf{Clase} & \textbf{Precisión} & \textbf{Recall} & \textbf{F1} \\")
print(r"\hline")
for cls, label in [('positive','Positivo'),('neutral','Neutro'),('negative','Negativo')]:
    r = h['report'][cls]
    print(f"{label} & {r['precision']:.2f} & {r['recall']:.2f} & {r['f1-score']:.2f} \\\\")
r = h['report']['macro avg']
print(r"\hline")
print(f"Macro avg & {r['precision']:.2f} & {r['recall']:.2f} & {r['f1-score']:.2f} \\\\")
print(r"\hline")
print(r"\end{tabular}")
print(r"\caption{Classification report del sistema híbrido (t=0.80) sobre el gold standard.}")
print(r"\label{tab:hybrid_report}")
print(r"\end{table}")
""")

# --------------------------------------------------------------------------
# Síntesis
# --------------------------------------------------------------------------
md("""\
## 7. Síntesis

| Hallazgo | Detalle |
|----------|---------|
| **FinBERT vs RoBERTa** | Diferencia mínima. La especialización en dominio financiero tiene impacto marginal en textos breves (mediana 39 palabras). |
| **Híbrido vs FinBERT** | Mejora sustancial de Macro-F1. El agente LLM cubre exactamente los casos que FinBERT no puede clasificar con certeza. |
| **Casos ambiguos** | FinBERT solo logra ~0.36 Macro-F1 en los 26 casos de baja confianza; Claude logra ~0.55 (+19 puntos en los casos difíciles). |
| **Selección de umbral** | Curva monótona en el sweep. El umbral canónico t=0.80 equilibra rendimiento y costo (26.3% de llamadas al LLM). |
| **Publinotas** | El filtro heurístico captura el 0.23% del corpus (69/30.000). El análisis de sentimiento no muestra sesgo positivo claro en las publinotas detectadas; se mantiene como medida preventiva. |
""")

# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------
nb.cells = cells
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
with open(OUT_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook generado: {OUT_PATH}")
