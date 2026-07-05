"""
Sistema híbrido FinBERT + agente LLM para clasificación de sentimiento.

Pipeline:
  1. FinBERT clasifica la oración.
  2. Si el score de confianza >= umbral → se usa la predicción de FinBERT.
  3. Si el score < umbral → se delega al agente Claude (claude-haiku-4-5-20251001).

El agente recibe: oración + entidad detectada → devuelve label + razonamiento.
Esto cubre los casos ambiguos (negaciones, ironía, contexto financiero técnico)
donde FinBERT no alcanza certeza suficiente.
"""

import os
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import anthropic
from transformers import pipeline as hf_pipeline

FINBERT_MODEL = "ProsusAI/finbert"
CLAUDE_MODEL = "claude-haiku-4-5-20251001"

SYSTEM_PROMPT = """\
You are a financial news sentiment classifier. Your task is to determine the \
sentiment of a news sentence toward a specific organization.

Rules:
- Label must be exactly one of: positive, neutral, negative
- Base your judgment on the tone toward the named organization, not the general topic
- Negations, irony, and financial jargon require careful reading
- Respond in JSON with keys "label" and "reasoning" (1-2 sentences max)
"""


def build_finbert_pipeline():
    return hf_pipeline(
        "sentiment-analysis",
        model=FINBERT_MODEL,
        truncation=True,
        max_length=512,
        return_all_scores=True,
    )


def _finbert_predict(text: str, finbert_pipe) -> tuple[str, float]:
    """Returns (label, confidence) from FinBERT."""
    scores = finbert_pipe(text[:512])[0]
    best = max(scores, key=lambda x: x["score"])
    return best["label"].lower(), best["score"]


def _call_llm_agent(text: str, entity: str, client: anthropic.Anthropic) -> dict:
    """Calls Claude to classify sentiment, returns {"label": ..., "reasoning": ...}."""
    import json

    user_msg = (
        f"Sentence: {text}\n"
        f"Organization to evaluate: {entity}\n\n"
        "Classify the sentiment of this sentence toward the organization. "
        'Reply with JSON only: {"label": "positive|neutral|negative", "reasoning": "..."}'
    )

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=150,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )

    raw = message.content[0].text.strip()
    try:
        result = json.loads(raw)
        label = result.get("label", "neutral").lower()
        if label not in {"positive", "neutral", "negative"}:
            label = "neutral"
        return {"label": label, "reasoning": result.get("reasoning", "")}
    except json.JSONDecodeError:
        # Fallback: try to extract label from raw text
        for candidate in ("positive", "negative", "neutral"):
            if candidate in raw.lower():
                return {"label": candidate, "reasoning": raw}
        return {"label": "neutral", "reasoning": raw}


def classify_hybrid(
    text: str,
    entity: str,
    finbert_pipe,
    client: anthropic.Anthropic,
    threshold: float = 0.80,
) -> dict:
    """
    Classifies sentiment using FinBERT first, delegates to Claude if confidence < threshold.

    Returns:
        {
            "label": str,
            "source": "finbert" | "llm",
            "finbert_label": str,
            "finbert_confidence": float,
            "reasoning": str | None,
        }
    """
    finbert_label, confidence = _finbert_predict(text, finbert_pipe)

    if confidence >= threshold:
        return {
            "label": finbert_label,
            "source": "finbert",
            "finbert_label": finbert_label,
            "finbert_confidence": round(confidence, 4),
            "reasoning": None,
        }

    # Low confidence → delegate to LLM agent
    llm_result = _call_llm_agent(text, entity, client)
    return {
        "label": llm_result["label"],
        "source": "llm",
        "finbert_label": finbert_label,
        "finbert_confidence": round(confidence, 4),
        "reasoning": llm_result["reasoning"],
    }


def run_hybrid_on_gold(gold_records: list[dict], threshold: float = 0.80) -> list[dict]:
    """
    Runs the hybrid system on a list of gold standard records.

    Each record must have: {"text": str, "entity": str, "label": str}
    Returns records with added fields: label_hybrid, source, finbert_label,
    finbert_confidence, reasoning.
    """
    finbert_pipe = build_finbert_pipeline()
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    results = []
    llm_calls = 0
    for rec in gold_records:
        pred = classify_hybrid(
            rec["text"], rec.get("entity", ""), finbert_pipe, client, threshold
        )
        row = {**rec, **{f"hybrid_{k}": v for k, v in pred.items()}}
        row["hybrid_label"] = pred["label"]
        if pred["source"] == "llm":
            llm_calls += 1
        results.append(row)

    total = len(results)
    print(
        f"[Hybrid] Threshold={threshold} | "
        f"LLM calls: {llm_calls}/{total} ({llm_calls/total:.1%})"
    )
    return results


def sweep_thresholds(
    gold_records: list[dict],
    thresholds: list[float] | None = None,
) -> list[dict]:
    """
    Sweeps multiple thresholds and returns Macro-F1 + LLM rate for each.
    Builds FinBERT and Anthropic client once, reuses across thresholds.

    gold_records: list of {"text", "entity", "label"} (label is the ground truth)
    """
    from sklearn.metrics import f1_score

    if thresholds is None:
        thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]

    finbert_pipe = build_finbert_pipeline()
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    # Pre-compute FinBERT predictions (avoid re-running for each threshold)
    fb_preds = [_finbert_predict(r["text"], finbert_pipe) for r in gold_records]

    sweep_results = []
    for threshold in thresholds:
        labels_true, labels_pred = [], []
        llm_calls = 0

        for i, rec in enumerate(gold_records):
            fb_label, confidence = fb_preds[i]
            if confidence >= threshold:
                label = fb_label
            else:
                llm_result = _call_llm_agent(rec["text"], rec.get("entity", ""), client)
                label = llm_result["label"]
                llm_calls += 1

            labels_true.append(rec["label"])
            labels_pred.append(label)

        macro_f1 = f1_score(
            labels_true, labels_pred,
            labels=["positive", "neutral", "negative"],
            average="macro",
            zero_division=0,
        )
        llm_rate = llm_calls / len(gold_records)
        sweep_results.append({
            "threshold": threshold,
            "macro_f1": round(macro_f1, 4),
            "llm_rate": round(llm_rate, 4),
            "llm_calls": llm_calls,
            "total": len(gold_records),
        })
        print(
            f"  threshold={threshold:.2f} | "
            f"Macro-F1={macro_f1:.4f} | "
            f"LLM rate={llm_rate:.1%} ({llm_calls}/{len(gold_records)})"
        )

    return sweep_results


if __name__ == "__main__":
    import json

    GOLD_PATH = os.path.join(
        os.path.dirname(__file__), "..", "dataset", "gold_standard_sentiment.json"
    )
    if not os.path.exists(GOLD_PATH):
        print(f"Gold standard no encontrado en {GOLD_PATH}")
        print("Generalo con: python create_gold_standard.py")
    else:
        with open(GOLD_PATH, encoding="utf-8") as f:
            gold = json.load(f)

        labeled = [r for r in gold if r.get("label")]
        print(f"Registros anotados: {len(labeled)}/{len(gold)}")

        if labeled:
            print("\n--- Sweep de umbrales ---")
            results = sweep_thresholds(labeled)
            print("\nResumen:")
            for r in results:
                print(f"  {r}")
