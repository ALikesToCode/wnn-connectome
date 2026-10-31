"""Score a Gemini model on the matched valid-B rows of scripts/gemini_sft_data.py (RESEARCH_20261031_SCALE_LLM.md).

Each row is asked once greedily (temperature 0) and once for 8 samples at temperature 1, whose mean estimates
the conditional mean (a greedy decode returns the mode, which shrinks toward zero). Responses are appended to
<data>/<tag>_responses.jsonl, so an interrupted run resumes without paying again. The weighted Pearson of each
prediction and of ENS6 on the same rows is reported, with a sequence bootstrap of the difference.

    PYTHONPATH=. .venv/bin/python scripts/gemini_sft_eval.py runs/gemini_sft_20261031 --tag tuned \
        --model projects/P/locations/us/endpoints/E
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from connectome.metric import weighted_pearson

_getaddrinfo = socket.getaddrinfo


def _ipv4(host, port, family=0, *args, **kwargs):
    """IPv6 routes to Google hang on this machine; resolve IPv4 only."""
    return _getaddrinfo(host, port, socket.AF_INET if family == 0 else family, *args, **kwargs)


socket.getaddrinfo = _ipv4
HOST = "https://aiplatform.us.rep.googleapis.com/v1/"
ANSWER = re.compile(r"(-?\d+)\s+(-?\d+)")


class Token:
    def __init__(self, mode="gcloud"):
        self.value, self.at, self.lock = "", 0.0, threading.Lock()
        self.mode = mode

    def get(self) -> str:
        with self.lock:
            if time.time() - self.at > 1200:
                if self.mode == "metadata":
                    req = urllib.request.Request(
                        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                        headers={"Metadata-Flavor": "Google"})
                    with urllib.request.urlopen(req, timeout=15) as response:
                        self.value = json.load(response)["access_token"]
                else:
                    self.value = subprocess.check_output(["gcloud", "auth", "print-access-token"],
                                                         env=os.environ, text=True, timeout=30).strip()
                self.at = time.time()
            return self.value


def call(model: str, example: dict, config: dict, token: Token, tries: int = 6) -> dict:
    body = json.dumps({"contents": example["contents"], "systemInstruction": example["systemInstruction"],
                       "generationConfig": config}).encode()
    for i in range(tries):
        req = urllib.request.Request(HOST + model + ":generateContent", body, method="POST", headers={
            "Authorization": f"Bearer {token.get()}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 503) or i == tries - 1:
                return {"error": e.code, "detail": e.read().decode()[:500]}
        except (urllib.error.URLError, TimeoutError):
            if i == tries - 1:
                return {"error": "network"}
        time.sleep(2 ** i)
    return {"error": "retries"}


def parse(resp: dict) -> list[tuple[float, float]]:
    out = []
    for c in resp.get("candidates", []):
        text = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []))
        m = ANSWER.search(text)
        if m:
            out.append((int(m.group(1)) / 100, int(m.group(2)) / 100))
    return out


def generation_modes(samples: int) -> dict:
    thinking = {"thinkingConfig": {"thinkingLevel": "MINIMAL"}}
    return {"greedy": {"temperature": 0.0, "candidateCount": 1, "maxOutputTokens": 16, **thinking},
            "sample": {"temperature": 1.0, "candidateCount": samples, "maxOutputTokens": 16, **thinking}}


def verify_access(model: str, example: dict, token: Token, samples: int):
    """Reject an incompatible remote identity or generation mode before recording evaluation rows."""
    for mode, config in generation_modes(samples).items():
        response = call(model, example, config, token, tries=1)
        if response.get("error") or not parse(response):
            raise RuntimeError(f"{mode} preflight failed: {response.get('error') or 'no parseable answer'}")


def score(y, p) -> float:
    return float(np.mean([weighted_pearson(y[:, k], p[:, k]) for k in range(2)]))


def bootstrap(y, a, b, seqs, n=2000, seed=0):
    """95% interval of score(a) - score(b), resampling whole sequences."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(seqs, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    diffs = []
    for _ in range(n):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        diffs.append(score(y[idx], a[idx]) - score(y[idx], b[idx]))
    return [round(float(q), 5) for q in np.quantile(diffs, [0.025, 0.975])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--model", required=True, help="endpoint or publisher model resource name")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=0, help="first n evaluation rows (0 = all)")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--auth", choices=("gcloud", "metadata"), default="gcloud")
    ap.add_argument("--preflight", action="store_true", help="verify both generation modes without writing responses")
    args = ap.parse_args()
    data = Path(args.data)
    examples = [json.loads(line) for line in (data / "eval.jsonl").read_text().splitlines()]
    if args.preflight:
        verify_access(args.model, examples[0], Token(args.auth), args.samples)
        print(json.dumps({"model": args.model, "preflight": "OK"}))
        return
    ev = np.load(data / "eval.npz")
    n = args.n or len(examples)
    path = data / f"{args.tag}_responses.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[(r["i"], r["mode"])] = r
    modes = generation_modes(args.samples)
    todo = [(i, m) for i in range(n) for m in modes if (i, m) not in done]
    token, lock = Token(args.auth), threading.Lock()

    def work(item):
        i, mode = item
        resp = call(args.model, examples[i], modes[mode], token)
        rec = {"i": i, "mode": mode, "answers": parse(resp), "usage": resp.get("usageMetadata"),
               "error": resp.get("error"), "detail": resp.get("detail")}
        with lock, open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
            done[item] = rec

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))

    y, ens6, seqs = ev["y"][:n], ev["ens6"][:n], ev["rows"][:n, 0]
    greedy = np.full((n, 2), np.nan)
    mean = np.full((n, 2), np.nan)
    for i in range(n):
        g, s = done[(i, "greedy")]["answers"], done[(i, "sample")]["answers"]
        if g:
            greedy[i] = g[0]
        if s:
            mean[i] = np.mean(s, 0)
    ok = ~np.isnan(greedy).any(1) & ~np.isnan(mean).any(1)
    tokens = sum((r.get("usage") or {}).get("promptTokenCount", 0) for r in done.values())
    res = {"tag": args.tag, "model": args.model, "rows": n, "parsed": int(ok.sum()), "prompt_tokens": tokens,
           "ens6": round(score(y[ok], ens6[ok]), 5),
           "gemini_greedy": round(score(y[ok], greedy[ok]), 5),
           "gemini_mean": round(score(y[ok], mean[ok]), 5),
           "mean_minus_ens6_ci": bootstrap(y[ok], mean[ok], ens6[ok], seqs[ok]),
           "errors": sum(1 for r in done.values() if r.get("error"))}
    np.savez(data / f"{args.tag}_preds.npz", greedy=greedy, mean=mean, ok=ok)
    (data / f"{args.tag}_result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
