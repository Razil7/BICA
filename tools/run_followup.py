"""Calibrate saved Qwen predictions and evaluate causal manipulation alerts."""
import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests

from perspectives import detect_with_positions
from run_qwen_test import MODEL, OUT as TEST_OUT, ROOT, URL, setup


OUT = ROOT / "tom_work/results/qwen_followup"
DEV = ROOT.parent / "BICA/tom_work/local_qwen3_8b/dev_100"
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
METHODS = ("direct", "rule_without_belief", "perspectives")


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def interval(delta, groups):
    rng = np.random.default_rng(554)
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    totals = np.array([delta[g].sum() for g in groups])[draws].sum(axis=1)
    sizes = np.array([len(g) for g in groups])[draws].sum(axis=1)
    return np.quantile(totals / sizes, [0.025, 0.975]).tolist()


def calibrate(ns):
    dev = pd.read_csv(DEV / "predictions.csv").rename(columns={"pre_belief": "pre", "post_belief": "post"})
    test = pd.read_csv(TEST_OUT / "predictions.csv")
    for frame, path, split in ((dev, DEV, "dev"), (test, TEST_OUT, "test")):
        protocol = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
        assert protocol["model"] == MODEL
        assert frame.id.is_unique and frame.id.tolist() == protocol["ids"]
        original = ns[split].set_index("id").loc[frame.id]
        assert np.array_equal(original.pre_belief, frame.pre) and np.array_equal(original.post_belief, frame.post)
        assert np.isfinite(frame.direct).all() and frame.direct.between(0, 100).all()
    assert len(dev) == 100 and len(test) == 781 and set(dev.id).isdisjoint(test.id)
    grid = np.linspace(0, 1, 101)
    loss = [float((dev.pre + a * (dev.direct - dev.pre) - dev.post).abs().mean()) for a in grid]
    alpha = float(grid[np.argmin(loss)])
    test["calibrated"] = test.pre + alpha * (test.direct - test.pre)
    errors = test[["direct", "no_change", "drift", "calibrated"]].sub(test.post, axis=0).abs()
    groups = list(test.groupby("statement").indices.values())
    result = {"alpha": alpha, "dev_n": len(dev), "test_n": len(test), "dev_grid": list(zip(grid.tolist(), loss)),
              "test_mae": errors.mean().to_dict(), "comparisons": {}}
    for base in ("direct", "no_change", "drift"):
        delta = (errors.calibrated - errors[base]).to_numpy()
        result["comparisons"][base] = {"delta": float(delta.mean()), "ci95": interval(delta, groups)}
    test[["id", "statement", "pre", "post", "direct", "calibrated", "no_change", "drift"]].to_csv(
        OUT / "calibration_predictions.csv", index=False)
    save("calibration.json", result)
    print("calibration", alpha, result["test_mae"], flush=True)


def detector_definitions(ns):
    cells = json.loads((ROOT / "ToM_antifraud.ipynb").read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for prefix, stop in (("PRESSURE_TYPES =", None), ("FACTS =", "DRIFT ="),
                         ("MENTALMANIP_URL =", "mentalmanip, craigslist ="),
                         ("DETECT_PRESSURE =", None), ("DETECT_STATEMENT =", None), ("DETECT_SYSTEM =", None)):
        source, = (s for s in sources if s.startswith(prefix))
        if prefix == "FACTS =":
            source = "\n".join(line for line in source.splitlines() if not line.startswith(stop))
        elif stop:
            source = source.split(stop)[0]
        exec(compile(source, prefix, "exec"), ns)


def sample_cases(ns):
    used = set()
    for folder in (ROOT / "tom_work/results", ROOT / "tom_work/results_flash_lite"):
        for file in [*folder.glob("det_*.csv"), *folder.glob("mm_natural_*.csv")]:
            used.update(pd.read_csv(file, usecols=["id"]).id)
    data = ns["load_mentalmanip"]()
    data = data[~data.id.isin(used) & data.turns.map(len).between(4, 10)].copy()
    data["order"] = data.id.map(lambda i: hashlib.sha256(f"554:early:{i}".encode()).hexdigest())
    rows = []
    for split, n in (("dev", 30), ("test", 50)):
        for label in (0, 1):
            cases = data[(data.split == split) & (data.label == label)].sort_values("order").head(n)
            assert len(cases) == n
            rows.extend(cases.itertuples(index=False))
    return rows


def model_client(ns):
    requests.get(URL + "/health", timeout=10).raise_for_status()
    model = ns["LLM"]("local", MODEL, keys=["loopback"], min_interval=0, max_retries=2,
                      extra={"chat_template_kwargs": {"enable_thinking": False}, "seed": 554})
    model.cache_path = OUT / "local__early.jsonl"
    if model.cache_path.exists():
        for line in model.cache_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            model.cache[record["key"]] = record

    def post(_, prompt, system, json_mode, temperature, max_tokens):
        return requests.post(URL + "/v1/chat/completions", timeout=180, allow_redirects=False,
                             json={"model": MODEL, "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": prompt}], "max_tokens": min(max_tokens, 512),
                                   "temperature": temperature, **model.extra, "response_format": {"type": "json_object"}})
    model._post = post
    return model


def score_dialogue(ns, model, row):
    errors = []

    class WithFallback:
        def call_json(self, prompt, *, tag, **kwargs):
            try:
                return model.call_json(prompt, tag=tag, **kwargs)
            except ValueError:
                errors.append(tag)
                fallback = {"det_direct": {"manipulative": False, "confidence": 0, "alarm_turn": None},
                            "det_parse": {"push": 0, "user_reaction": "neutral"},
                            "stance_v2": {"stance": "unclear", "quote": ""}}[tag]
                return kwargs["validate"](fallback)

    client = WithFallback()
    weights = next(value for value in ns["DETECT_WEIGHTS"].values() if "pressure" in value)
    parses = ns["parse_turns_symmetric"](row.turns, model=client, mode="steps")
    # Notebook prompts are causal. The stored parse for a turn depends only
    # on its prefix and is reused by both rule variants.
    def cached_parse(turns, **kwargs):
        assert turns == row.turns
        return parses

    _, trace = detect_with_positions(row.turns, client, cached_parse, ns["detect_states"], weights)
    ablated = {turn: risk for _, series in ns["detect_states"](
        row.turns, parses, {k: v for k, v in weights.items() if k != "credence"}).values()
               for turn, risk, _ in series}
    scores = {name: [] for name in METHODS}
    predictions = {}
    for fraction in FRACTIONS:
        turn = math.ceil(fraction * len(row.turns))
        if turn not in predictions:
            predictions[turn] = ns["det_direct"](SimpleNamespace(turns=row.turns[:turn]), model=client)
        scores["direct"].append(predictions[turn]["confidence"])
        scores["rule_without_belief"].append(max(ablated[i] for i in range(1, turn + 1)))
        scores["perspectives"].append(max(t["risk"] for t in trace[:turn]))
    return dict(id=row.id, split=row.split, label=row.label, turns=len(row.turns), scores=scores, fallbacks=errors)


def metrics(records):
    result = {}
    alerts_by_method = {}
    test = [r for r in records if r["split"] == "test"]
    y = np.array([r["label"] == 1 for r in test])
    for method in METHODS:
        dev = [r for r in records if r["split"] == "dev" and r["label"] == 0]
        max_negative = np.array([max(r["scores"][method]) for r in dev])
        # Smallest threshold with <=10% full-dialogue false alarms on dev.
        candidates = [0, *np.nextafter(np.unique(max_negative), np.inf)]
        threshold = min(t for t in candidates if np.mean(max_negative >= t) <= 0.10)
        x = np.array([r["scores"][method] for r in test])
        alerts = np.maximum.accumulate(x >= threshold, axis=1)
        alerts_by_method[method] = alerts
        result[method] = dict(threshold=float(threshold), dev_fpr=float(np.mean(max_negative >= threshold)),
                              test_fpr=alerts[~y].mean(axis=0).tolist(),
                              test_recall=alerts[y].mean(axis=0).tolist(),
                              n_positive=int(y.sum()), n_negative=int((~y).sum()))
    comparisons = {}
    for base in ("direct", "rule_without_belief"):
        for name, mask, step in (("half_recall", y, 1), ("final_fpr", ~y, 3)):
            delta = (alerts_by_method["perspectives"][mask, step].astype(int)
                     - alerts_by_method[base][mask, step].astype(int))
            comparisons[f"{base}_{name}"] = dict(delta=float(delta.mean()),
                                                  ci95=interval(delta, np.arange(len(delta)).reshape(-1, 1)))
    return dict(methods=result, comparisons=comparisons)


def early(ns, prepare):
    detector_definitions(ns)
    rows = sample_cases(ns)
    protocol = dict(dataset="MentalManip_con", model=MODEL, checkpoints=FRACTIONS, dev_per_label=30, test_per_label=50,
                    excluded="IDs in prior detector result files", threshold="smallest with <=10% full-dialogue dev FPR",
                    primary="recall by midpoint and whole-dialogue FPR; paired intervals by dialogue",
                    ablation="same parse and components; no belief term",
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    data_sha256=hashlib.sha256((ns["DATA_DIR"] / "mentalmanip_con.csv").read_bytes()).hexdigest(),
                    cases=[dict(id=r.id, label=r.label, split=r.split, turns=len(r.turns)) for r in rows])
    manifest = OUT / "early_protocol.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != json.loads(json.dumps(protocol)):
        raise RuntimeError("Early-warning protocol changed")
    save("early_protocol.json", protocol)
    print(f"Fixed {len(rows)} dialogues, {sum(len(r.turns) for r in rows)} turns", flush=True)
    if prepare:
        return
    ns["CACHE_DIR"] = OUT
    client = model_client(ns)
    path = OUT / "early_scores.jsonl"
    done = {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}
    with ThreadPoolExecutor(max_workers=8) as pool, path.open("a", encoding="utf-8") as file:
        for record in pool.map(lambda r: score_dialogue(ns, client, r), [r for r in rows if r.id not in done]):
            done[record["id"]] = record
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            if len(done) % 10 == 0:
                print(f"{len(done)}/{len(rows)}", flush=True)
    assert set(done) == {r.id for r in rows}
    result = metrics(list(done.values()))
    result["fallbacks"] = {tag: sum(r["fallbacks"].count(tag) for r in done.values())
                           for tag in ("det_direct", "det_parse", "stance_v2")}
    result["usage"] = dict(client.usage)
    save("early_metrics.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("calibrate", "prepare", "early"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ns = setup()
    if args.task == "calibrate":
        calibrate(ns)
    else:
        early(ns, args.task == "prepare")
