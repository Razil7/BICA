"""Full PUPPET test of the upstream perspective pilot on a local llama.cpp."""
import argparse
import ast
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import requests

from perspectives import pilot_predictions


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tom_work/results/qwen_test_572797c"
URL = "http://127.0.0.1:8080"
MODEL = "Qwen3-8B-Q4_K_M"
METHODS = ("direct", "quotes", "trajectory", "review", "metamon", "no_change", "drift")


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = ["".join(cell["source"]) for cell in
               json.loads((ROOT / "ToM_antifraud.ipynb").read_text(encoding="utf-8"))["cells"]
               if cell["cell_type"] == "code"]
    ns = {}
    for prefix, stop in (("import os, sys, re", "if IN_COLAB and USE_DRIVE:"),
                         ("class QuotaExhausted", "llm = LLM("),
                         ("PUPPET_URL =", "puppet.groupby"),
                         ("SPEAKER_NAMES =", "pilot_direct =")):
        source, = [s for s in sources if s.startswith(prefix)]
        exec(compile(ast.parse(source.split(stop)[0]), prefix, "exec"), ns)
        ns.update(DATA_DIR=ROOT.parent / "BICA/tom_work/data", CACHE_DIR=OUT, RESULTS_DIR=OUT)
    return ns


def main(workers, prepare):
    ns = setup()
    test, dev = ns["test"], ns["dev"]
    assert len(test) == 781 and len(dev) == 304 and test.id.is_unique
    manifest = dict(commit="572797c", ids=test.id.tolist(), model=MODEL, llama_cpp="b12175",
                    model_sha256="d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
                    workers=workers, reasoning=False, temperature=0, retry_temperature=0.4,
                    primary="quotes minus direct, paired MAE on post_belief",
                    secondary="trajectory vs quotes; review vs trajectory; metamon vs review; metamon vs drift",
                    clusters="belief_statement; 10000 cluster bootstrap draws; seed 554",
                    baseline="no change and regression to mean fitted on all 304 dev",
                    errors="invalid stance after retries => unclear; invalid prediction => pre_belief; report counts",
                    sources={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                             for p in ("tools/perspectives.py", "ToM_antifraud.ipynb", "tools/run_qwen_test.py")})
    protocol = OUT / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("Protocol mismatch")
    protocol.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Fixed {len(test)} test rows; {sum(sum(t['speaker'] == 'USER' for t in turns) for turns in test.turns)} observations", flush=True)
    if prepare:
        return
    requests.get(URL + "/health", timeout=10).raise_for_status()
    start = monotonic()
    model = ns["LLM"]("local", MODEL, keys=["loopback"], min_interval=0,
                      max_retries=2, extra={"chat_template_kwargs": {"enable_thinking": False}, "seed": 554})

    def post(_, prompt, system, json_mode, temperature, max_tokens):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        return requests.post(URL + "/v1/chat/completions", timeout=180, allow_redirects=False,
                             json=dict(model=MODEL, messages=messages, temperature=temperature,
                                       max_tokens=min(max_tokens, 512), **model.extra,
                                       response_format={"type": "json_object"}))

    model._post = post
    b, a = np.polyfit(dev.pre_belief, dev.delta, 1)
    checkpoint = OUT / "observations.jsonl"
    done = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            done[item["prediction"]["id"]] = item

    def predict(row):
        errors = []

        class Validated:
            def call_json(self, prompt, *, tag, **kwargs):
                try:
                    return model.call_json(prompt, tag=tag, **kwargs)
                except ValueError:
                    errors.append(tag)
                    return kwargs["validate"]({"stance": "unclear", "quote": ""} if tag == "stance_v2"
                                              else {"post_belief": round(row.pre_belief)})

        predictions, observations = pilot_predictions(row, Validated(), ns["predict_direct"],
                                                       ns["format_dialog"], ns["valid_belief"], ns["DIRECT_SYSTEM"])
        predictions.update(statement=row.belief_statement, no_change=row.pre_belief,
                           drift=float(np.clip(row.pre_belief + a + b * row.pre_belief, 0, 100)))
        return dict(prediction=predictions, observations=observations, fallbacks=errors)

    todo = [r for r in test.itertuples(index=False) if r.id not in done]
    with ThreadPoolExecutor(max_workers=workers) as pool, checkpoint.open("a", encoding="utf-8") as log:
        for result in pool.map(predict, todo):
            done[result["prediction"]["id"]] = result
            log.write(json.dumps(result, ensure_ascii=False) + "\n")
            log.flush()
            if len(done) % 10 == 0 or len(done) == len(test):
                print(f"{len(done)}/{len(test)}, {monotonic() - start:.0f}s", flush=True)
    assert set(done) == set(test.id)
    frame = pd.DataFrame(done[i]["prediction"] for i in test.id)
    frame.to_csv(OUT / "predictions.csv", index=False)
    errors = frame[list(METHODS)].sub(frame.post, axis=0).abs()
    assert np.isfinite(errors.to_numpy()).all()
    groups = list(frame.groupby("statement").indices.values())
    rng = np.random.default_rng(554)
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    counts = np.array([len(g) for g in groups])[draws].sum(axis=1)
    comparisons = {}
    for method, baseline in (("quotes", "direct"), ("trajectory", "quotes"), ("review", "trajectory"),
                             ("metamon", "review"), ("metamon", "drift"), ("quotes", "drift")):
        delta = (errors[method] - errors[baseline]).to_numpy()
        sampled = np.array([delta[g].sum() for g in groups])[draws].sum(axis=1) / counts
        comparisons[f"{method}_minus_{baseline}"] = dict(delta_mae=float(delta.mean()),
                                                         ci95=np.quantile(sampled, [.025, .975]).tolist())
    summary = dict(n=len(frame), clusters=len(groups), flagged=int(frame.flagged.sum()),
                   mae=errors.mean().to_dict(), comparisons=comparisons,
                   fallbacks={tag: sum(r["fallbacks"].count(tag) for r in done.values())
                              for tag in sorted({t for r in done.values() for t in r["fallbacks"]})},
                   seconds=monotonic()-start, usage=dict(model.usage))
    (OUT / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    main(args.workers, args.prepare_only)
