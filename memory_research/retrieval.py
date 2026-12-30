"""Measure evidence retrieval on the public LongMemEval-S dataset."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
STOP = set("a an the and or in which on at of to i my me did do does how is was that it for what who with when".split())


def words(text):
    return [word for word in TOKEN.findall(text.lower()) if word not in STOP]


def bm25(query, sessions):
    terms = set(words(query))
    lengths = []
    occurrences = []
    document_frequency = Counter()
    for session in sessions:
        tokens = words(" ".join(turn["content"] for turn in session))
        lengths.append(len(tokens))
        matching = Counter(token for token in tokens if token in terms)
        document_frequency.update(matching.keys())
        occurrences.append(matching)

    average_length = max(1, sum(lengths) / len(lengths))
    scores = []
    for length, matching in zip(lengths, occurrences):
        denominator = 1.2 * (0.25 + 0.75 * length / average_length)
        score = sum(
            math.log1p((len(sessions) - document_frequency[token] + 0.5) /
                       (document_frequency[token] + 0.5)) * frequency * 2.2 /
            (frequency + denominator)
            for token, frequency in matching.items()
        )
        scores.append(score)
    return scores


def rankings(question):
    dates = question["haystack_dates"]
    indices = list(range(len(dates)))
    scores = bm25(question["question"], question["haystack_sessions"])
    newest = sorted(indices, key=dates.__getitem__, reverse=True)
    lexical = sorted(indices, key=lambda i: (scores[i], dates[i]), reverse=True)
    # Temporal bias is intentionally weak so lexical relevance remains the main signal.
    recency_rank = {candidate: rank for rank, candidate in enumerate(newest)}
    fusion = sorted(lexical, key=lambda i: scores[i] + 0.6 / (1 + recency_rank[i]), reverse=True)
    return {"recent": newest, "bm25": lexical, "bm25_recency": fusion}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    questions = json.loads(args.dataset.read_bytes())
    groups = defaultdict(list)
    skipped = 0
    for question in questions:
        if question["question_id"].endswith("_abs"):
            skipped += 1
            continue
        labels = set(question["answer_session_ids"])
        ids = question["haystack_session_ids"]
        if not labels or not labels.issubset(ids):
            raise ValueError(f"Missing gold sessions for {question['question_id']}")
        for method, candidates in rankings(question).items():
            hits = len(labels.intersection(ids[i] for i in candidates[:args.k]))
            metrics = (hits > 0, hits == len(labels), hits / len(labels))
            groups["all", method].append(metrics)
            groups[question["question_type"], method].append(metrics)

    report = {"dataset": "LongMemEval-S cleaned", "k": args.k, "source_rows": len(questions),
              "abstention_excluded": skipped, "results": {}}
    for (group, method), values in sorted(groups.items()):
        hits, all_hits, recall = zip(*values)
        report["results"].setdefault(group, {})[method] = {
            "n": len(values), "hit": sum(hits), "all_evidence": sum(all_hits),
            "mean_recall": sum(recall) / len(values),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for group in ("all", "knowledge-update"):
        print(group, json.dumps(report["results"][group]))


if __name__ == "__main__":
    main()
