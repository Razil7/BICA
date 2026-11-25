"""Replay early scores offline with matched rounding for the ablation."""
import json

import numpy as np

from run_followup import MODEL, OUT, detector_definitions, metrics, sample_cases, save, score_dialogue, setup


def main():
    ns = setup()
    detector_definitions(ns)
    ns["CACHE_DIR"] = OUT
    model = ns["LLM"]("local", MODEL, keys=[], min_interval=0,
                      extra={"chat_template_kwargs": {"enable_thinking": False}, "seed": 554})
    for line in (OUT / "local__early.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        model.cache[record["key"]] = record

    def offline(*args):
        raise RuntimeError("Missing local response during offline replay")

    model._request = offline
    original = ns["detect_states"]
    full_weights = next(value for value in ns["DETECT_WEIGHTS"].values() if "pressure" in value)

    def aligned(turns, parses, weights):
        result = original(turns, parses, full_weights)
        if "credence" in weights:
            return result
        return {speaker: (state, [(turn, round(sum(weight * parts[field]
                                                   for field, weight in weights.items()), 3), parts)
                                  for turn, _, parts in series])
                for speaker, (state, series) in result.items()}

    previous = [json.loads(line) for line in (OUT / "early_scores.jsonl").read_text(encoding="utf-8").splitlines()]
    replayed = [score_dialogue(dict(ns, detect_states=aligned), model, row) for row in sample_cases(ns)]
    assert len(previous) == len(replayed) == 160
    differences = []
    for before, after in zip(previous, replayed, strict=True):
        for key in ("id", "split", "label", "turns", "fallbacks"):
            assert before[key] == after[key]
        for name in ("direct", "perspectives"):
            assert before["scores"][name] == after["scores"][name]
        differences.extend(abs(np.array(before["scores"]["rule_without_belief"])
                               - np.array(after["scores"]["rule_without_belief"])))
    result = metrics(replayed)
    result["max_rounding_delta"] = float(max(differences))
    result["changed_checkpoints_by_split"] = {
        split: sum(a != b for r in replayed if r["split"] == split
                   for a, b in zip(r["scores"]["rule_without_belief"], r["scores"]["perspectives"], strict=True))
        for split in ("dev", "test")}
    result["fallbacks"] = {tag: sum(r["fallbacks"].count(tag) for r in replayed)
                           for tag in ("det_direct", "det_parse", "stance_v2")}
    (OUT / "early_scores_matched.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in replayed), encoding="utf-8")
    save("early_metrics_matched.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
