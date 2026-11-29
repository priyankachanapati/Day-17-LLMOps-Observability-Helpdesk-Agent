"""Calibrate the long-term-memory recall threshold on a small fixed set of facts and questions (local, no API).

Writes results/phase2/recall-calibration.json: the cosine similarity of every question to every fact, and for each
threshold how many related questions keep their correct fact and how many unrelated questions recall anything.

    python -m phase2_memory.calibrate_recall
"""

from __future__ import annotations

import json
import tempfile

from common.config import RESULTS

from .long_term import LongTermMemory

FACTS = {
    "laptop": "jsmith uses a ThinkPad X1 Carbon laptop.",
    "contact": "jsmith prefers email updates instead of phone calls.",
    "team": "jsmith works in the Finance team.",
}
RELATED = {
    "Which laptop model do I have?": "laptop",
    "Do I prefer email or phone updates?": "contact",
    "Which laptop do I use and how do I like to be contacted?": "laptop",
    "How should support contact me?": "contact",
    "What team am I in?": "team",
}
UNRELATED = ["What is the capital of Peru?", "Reset my VPN password", "Is ticket TCK-1042 resolved?"]
THRESHOLDS = [0.10, 0.15, 0.20, 0.30]


def main() -> None:
    m = LongTermMemory(tempfile.mkdtemp(prefix="recall-cal-"))
    for f in FACTS.values():
        m.remember("jsmith", f)
    rows = []
    for q in list(RELATED) + UNRELATED:
        hits = m.recall("jsmith", q, k=3, min_similarity=-1.0)
        rows.append(
            {
                "question": q,
                "expected": FACTS.get(RELATED.get(q, ""), None),
                "ranked": [{"fact": h.fact, "similarity": h.similarity} for h in hits],
            }
        )
    summary = []
    for t in THRESHOLDS:
        kept = sum(
            1 for r in rows if r["expected"] and r["ranked"][0]["fact"] == r["expected"] and r["ranked"][0]["similarity"] >= t
        )
        false = sum(1 for r in rows if r["expected"] is None and r["ranked"][0]["similarity"] >= t)
        summary.append(
            {"threshold": t, "related_recalled": f"{kept}/{len(RELATED)}", "unrelated_with_a_recall": f"{false}/{len(UNRELATED)}"}
        )
    out = {
        "model": m.embedder.model_name,
        "facts": list(FACTS.values()),
        "rows": rows,
        "by_threshold": summary,
        "chosen_threshold": 0.15,
    }
    path = RESULTS / "phase2" / "recall-calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    for r in rows:
        best = r["ranked"][0]
        mark = "related " if r["expected"] else "UNRELATED"
        ok = "" if not r["expected"] else ("top=correct" if best["fact"] == r["expected"] else "top=WRONG")
        print(f"{mark} {best['similarity']:>7.4f}  {ok:12} {r['question']}")
    for s in summary:
        print(
            f"threshold {s['threshold']:.2f}: related recalled {s['related_recalled']}, "
            f"unrelated with a recall {s['unrelated_with_a_recall']}"
        )
    print(f"saved {path.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
