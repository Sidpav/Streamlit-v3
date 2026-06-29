from __future__ import annotations

import re
from collections import defaultdict

VALUE_RE = re.compile(r"(?:₹|Rs\.?|INR)?\s*[-+]?\d[\d,]*(?:\.\d+)?\s*(?:%|x|times|crore|cr|lakh crore|bn|billion|mn|million|₹)?", re.I)
SENT_RE = re.compile(r"(?<=[.!?])\s+")

POSITIVE_TERMS = [
    "growth", "grew", "increase", "increased", "improved", "strong", "robust", "higher",
    "recovery", "expanded", "expansion", "profit", "margin", "demand", "outperformed",
    "record", "best-ever", "leadership", "opportunity", "target", "guidance"
]
CAUTION_TERMS = [
    "risk", "decline", "declined", "lower", "pressure", "compressed", "compression", "weak",
    "concern", "challenge", "unclear", "missing", "not available", "pending", "volatile",
    "cost", "debt", "loss", "penalty", "regulatory", "delay", "slowdown", "uncertain"
]

GENERIC_METRICS = [
    "revenue", "sales", "ebitda", "pat", "profit", "margin", "cash", "debt", "capex",
    "target", "guidance", "valuation", "price", "date", "timeline", "growth", "volume",
    "cost", "risk", "customer", "market", "approval", "trial", "policy", "compliance"
]


def _sentences(text: str) -> list[str]:
    parts = SENT_RE.split(re.sub(r"\s+", " ", text or "").strip())
    return [p.strip() for p in parts if len(p.strip()) > 40]


def _query_terms(query: str) -> list[str]:
    q = (query or "").lower()
    terms = [m for m in GENERIC_METRICS if m in q]
    if not terms:
        # fallback to important non-stop words from query
        stop = {"are", "there", "any", "the", "and", "or", "in", "of", "for", "to", "what", "how", "is", "does", "do", "with", "a", "an"}
        terms = [w for w in re.findall(r"[a-zA-Z]{4,}", q) if w not in stop][:5]
    return terms[:8]


def heuristic_discrepancies(user_query: str, chunks: list[dict], limit: int = 3) -> list[dict]:
    """Lightweight fallback to produce demo-visible discrepancy candidates from retrieved chunks.

    This is not a replacement for the LLM. It flags candidate mismatches/ambiguities when the LLM
    returns nothing, especially in mock mode or when using small models.
    """
    terms = _query_terms(user_query)
    candidates = []

    # 1) Numeric value spread for same query-related term across retrieved chunks.
    by_term = defaultdict(list)
    for c in chunks:
        text = c.get("text", "")
        lower = text.lower()
        for term in terms:
            if term and term in lower:
                # collect sentence-level evidence with values
                for s in _sentences(text):
                    if term in s.lower() and VALUE_RE.search(s):
                        vals = VALUE_RE.findall(s)
                        by_term[term].append((c, s, vals[:4]))
                        break

    for term, items in by_term.items():
        unique_vals = []
        for _, _, vals in items:
            for v in vals:
                norm = re.sub(r"\s+", " ", v.strip())
                if norm not in unique_vals:
                    unique_vals.append(norm)
        if len(items) >= 2 and len(unique_vals) >= 2:
            ev = []
            for c, s, vals in items[:3]:
                ev.append({
                    "chunk_id": c.get("chunk_id", "N/A"),
                    "source": c.get("source", "Unknown"),
                    "quote_or_phrase": s[:350]
                })
            candidates.append({
                "id": f"INC-{len(candidates)+1:03d}",
                "severity": "MEDIUM",
                "type": "Potential Value / Scope Mismatch",
                "chunk_ids": list(dict.fromkeys([e["chunk_id"] for e in ev])),
                "title": f"Multiple values found around '{term}'",
                "description": f"The retrieved chunks mention different values around '{term}'. This may be a true discrepancy, or it may be due to different periods, scopes, units, or definitions. It should be reconciled before relying on the answer.",
                "evidence": ev,
                "why_it_matters": "Different values for the same topic can change the interpretation of the answer if the period, scope, or unit is not clearly separated.",
                "suggested_resolution": "Check whether the values refer to the same period, source, scope, and unit. If not, label them separately instead of treating them as conflicting."
            })
        if len(candidates) >= limit:
            return candidates[:limit]

    # 2) Availability conflict: unavailable/missing vs provided values.
    unavailable = []
    provided = []
    for c in chunks:
        for s in _sentences(c.get("text", "")):
            sl = s.lower()
            if any(x in sl for x in ["not available", "not disclosed", "missing", "unavailable"]):
                unavailable.append((c, s))
            elif VALUE_RE.search(s) and any(t in sl for t in terms):
                provided.append((c, s))
    if unavailable and provided:
        ev = []
        for c, s in (unavailable[:1] + provided[:2]):
            ev.append({"chunk_id": c.get("chunk_id", "N/A"), "source": c.get("source", "Unknown"), "quote_or_phrase": s[:350]})
        candidates.append({
            "id": f"INC-{len(candidates)+1:03d}",
            "severity": "HIGH",
            "type": "Source Conflict",
            "chunk_ids": list(dict.fromkeys([e["chunk_id"] for e in ev])),
            "title": "Information appears unavailable in one place but available elsewhere",
            "description": "One retrieved chunk suggests information is unavailable or missing, while another retrieved chunk appears to provide related evidence. This needs reconciliation.",
            "evidence": ev,
            "why_it_matters": "The system should not tell the user that evidence is unavailable if another retrieved chunk contains relevant evidence.",
            "suggested_resolution": "Confirm whether the available evidence is the same metric/claim and whether it is current, comparable, and source-supported."
        })
    return candidates[:limit]


def heuristic_novel_insights(user_query: str, chunks: list[dict], limit: int = 3) -> list[dict]:
    terms = _query_terms(user_query)
    positives = []
    cautions = []
    valued = []
    for c in chunks:
        for s in _sentences(c.get("text", "")):
            sl = s.lower()
            relevant = any(t in sl for t in terms) or any(t in sl for t in POSITIVE_TERMS + CAUTION_TERMS)
            if not relevant:
                continue
            rec = (c, s)
            if any(t in sl for t in POSITIVE_TERMS):
                positives.append(rec)
            if any(t in sl for t in CAUTION_TERMS):
                cautions.append(rec)
            if VALUE_RE.search(s):
                valued.append(rec)

    insights = []
    if positives and cautions:
        ev = []
        for c, s in (positives[:1] + cautions[:2]):
            ev.append({"chunk_id": c.get("chunk_id", "N/A"), "source": c.get("source", "Unknown"), "quote_or_phrase": s[:350]})
        insights.append({
            "id": "NOV-001",
            "strength": "HIGH",
            "category": "Evidence Tension",
            "chunk_ids": list(dict.fromkeys([e["chunk_id"] for e in ev])),
            "title": "Positive narrative should be read alongside caution signals",
            "insight": "The retrieved chunks contain both positive performance/growth language and cautionary signals. The useful insight is not just the headline improvement, but whether the improvement is sustainable after considering the disclosed risks, pressures, or unclear assumptions.",
            "evidence": ev,
            "why_it_matters": "This helps the user avoid accepting a positive headline without checking the conditions that could weaken it.",
            "suggested_follow_up": "Ask whether the positive trend is supported by recurring drivers, comparable metrics, and quantified risk impact."
        })

    if len(valued) >= 2:
        ev = []
        seen = set()
        for c, s in valued:
            key = c.get("chunk_id")
            if key in seen:
                continue
            seen.add(key)
            ev.append({"chunk_id": c.get("chunk_id", "N/A"), "source": c.get("source", "Unknown"), "quote_or_phrase": s[:350]})
            if len(ev) == 3:
                break
        insights.append({
            "id": f"NOV-{len(insights)+1:03d}",
            "strength": "MEDIUM",
            "category": "Trend Pattern",
            "chunk_ids": list(dict.fromkeys([e["chunk_id"] for e in ev])),
            "title": "The answer may depend on connecting multiple metrics, not one fact",
            "insight": "Several retrieved chunks contain numeric evidence relevant to the query. A stronger answer should connect these values rather than summarize them separately, because the relationship between the metrics may reveal the real driver or risk.",
            "evidence": ev,
            "why_it_matters": "Novelty often comes from the relationship between numbers, such as growth versus margin, profit versus cash, or targets versus actual performance.",
            "suggested_follow_up": "Ask for a metric bridge or driver explanation using the same retrieved chunks."
        })

    # Remove duplicate IDs and cap
    return insights[:limit]
