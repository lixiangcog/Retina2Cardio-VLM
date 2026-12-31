"""Evaluate saved reports with independent references or blinded reviewer ratings."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from .cohort import index, records
from .evidence import decode, dump, sha_file, validate_report

CU = ("appropriate", "minor_revision", "inappropriate", "potentially_harmful", "not_assessable")
CLAIM = ("pass", "fail")


def rouge_l(a, b):
    """Case-folded word tokens with individual Han characters, LCS F1."""

    def tokenize(text):
        return re.findall(r"[\u3400-\u9fff]|[a-z0-9]+|[^\W_]", text.casefold())

    x, y = tokenize(a), tokenize(b)
    if not x or not y:
        raise ValueError("Nonempty tokenized reports required")
    dp = [0] * (len(y) + 1)
    for token in x:
        last = 0
        for j, c in enumerate(y, 1):
            old = dp[j]
            dp[j] = last + 1 if token == c else max(dp[j], dp[j - 1])
            last = old
    return 2 * dp[-1] / (len(x) + len(y))


def text_scores(generated, reference, model, layers):
    from bert_score import BERTScorer

    if len(generated) != len(reference) or not generated or not model.is_dir() or layers < 1:
        raise ValueError("Expected complete report pairs and a local BERT model")
    overlap = [rouge_l(g, r) for g, r in zip(generated, reference)]
    scorer = BERTScorer(
        model_type=str(model),
        num_layers=layers,
        device="cpu",
        idf=False,
        rescale_with_baseline=False,
    )
    for text in (*generated, *reference):
        if len(scorer._tokenizer.encode(text)) > min(
            scorer._tokenizer.model_max_length, scorer._model.config.max_position_embeddings
        ):
            raise ValueError("BERT context exceeded. No silent truncation.")
    _, _, f1 = scorer.score(generated, reference)
    if not f1.isfinite().all():
        raise ValueError("Nonfinite BERTScore")
    return dict(
        n=len(overlap),
        rouge_l=float(np.mean(overlap)),
        bertscore_f1=float(f1.mean()),
        layers=layers,
        idf=False,
        rescaled=False,
        files={f.name: sha_file(f) for f in model.iterdir() if f.is_file()},
    )


def fleiss(counts):
    """Each row has exactly three independent expert votes."""
    x = np.asarray(counts, dtype=float)
    if x.ndim != 2 or not len(x) or not (x.sum(1) == 3).all() or (x < 0).any():
        raise ValueError("Expected three ratings per unit")
    agreement = ((x * (x - 1)).sum(1) / 6).mean()
    chance = ((x.sum(0) / x.sum()) ** 2).sum()
    return float((agreement - chance) / (1 - chance)) if chance < 1 else None


def panel(rows):
    result = {}
    units = {f"CU{i}": CU for i in range(1, 6)} | {f"C{i}": CLAIM for i in range(1, 7)}
    for row in rows:
        if set(row["votes"]) != set(units):
            raise ValueError("Each report needs five review units and six grounding categories")
    for name, categories in (("appropriateness", CU), ("grounding", CLAIM)):
        counts, passed = [], {}
        for unit, options in units.items():
            if options != categories:
                continue
            passed[unit] = 0
            for row in rows:
                votes = row["votes"][unit]
                if not isinstance(votes, list) or len(votes) != 3 or not set(votes) <= set(options):
                    raise ValueError("Three valid expert votes required")
                c = Counter(votes)
                counts.append([c[k] for k in options])
                decision, n = c.most_common(1)[0]
                if n == 1:
                    decision = row.get("adjudicated", {}).get(unit)
                    if decision not in options:
                        raise ValueError("Provide conservative clinical adjudication for ties")
                passed[unit] += int(decision in ("appropriate", "minor_revision", "pass"))
        result[name] = dict(
            passed=sum(passed.values()),
            total=len(counts),
            passed_by_unit=passed,
            rate=sum(passed.values()) / len(counts),
            fleiss_kappa=fleiss(counts),
        )
    return result


def review(run, rows, model=None, layers=None):
    bound = decode((run / "split.json").read_text())["test"]
    cases = index(rows)
    if not cases or not set(cases) <= set(bound):
        raise ValueError("Only held-out reports can be reviewed")
    generated = []
    for i, (key, h) in enumerate(bound.items()):
        if key not in cases:
            continue
        ep = decode((run / "predictions" / str(i) / "episode.json").read_text())
        if not ep["report_qc"] or ep["report_error"] or ep["input_source_key"] != h:
            raise ValueError("Invalid prediction or source")
        validate_report(ep["report"], ep["evidence"])
        text = ep["report"]["report"]
        item = cases[key]
        if (
            item["input_source_key"] != h
            or item["report_sha256"] != sha256(text.encode()).hexdigest()
        ):
            raise ValueError("Review not bound to actual prediction")
        generated.append(text)
    if model:
        if set(cases) != set(bound):
            raise ValueError("Full held-out reference coverage required")
        return text_scores(generated, [cases[k]["reference"] for k in bound], model, layers)
    return panel(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--bert", type=Path)
    p.add_argument("--layers", type=int)
    a = p.parse_args()
    if bool(a.bert) != bool(a.layers):
        p.error("Supply both --bert and --layers for automated report evaluation")
    result = review(a.run, records(a.manifest), a.bert, a.layers)
    result["synthetic_fixture"] = decode((a.run / "run.json").read_text())["synthetic_fixture"]
    dump(a.output, result)


if __name__ == "__main__":
    main()
