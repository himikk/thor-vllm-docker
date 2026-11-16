#!/usr/bin/env python3
"""Determinism check against a running server (restore of /tmp verify_v3.py).

Usage: python3 verify_v3.py [BASE_URL]
E1: 8 identical short greedy requests  -> count unique outputs (expect 1)
E2: 6 identical long greedy requests   -> count unique outputs (expect 1)
"""
import json, sys, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8001"
MODEL = "qwen3.8-flash-next"

def ask(prompt, max_tokens):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["choices"][0]["message"]["content"]

def run(name, prompt, max_tokens, n):
    outs = [ask(prompt, max_tokens) for _ in range(n)]
    uniq = len(set(outs))
    print(f"[{name}] unique={uniq}/{n} (длина {min(map(len, outs))}..{max(map(len, outs))})")
    if uniq > 1:
        first = outs[0]
        for o in outs[1:]:
            for i, (a, b) in enumerate(zip(first, o)):
                if a != b:
                    print(f"  первое расхождение на символе {i}: {first[max(0,i-40):i+40]!r} vs {o[max(0,i-40):i+40]!r}")
                    break
            else:
                print(f"  префикс {len(o)} совпадает, дальше расходятся")
    return uniq

if __name__ == "__main__":
    e1 = run("E1 short x8", "Explain the purpose of a merge sort in three sentences.", 512, 8)
    e2 = run("E2 long x6",
             "Write a detailed step-by-step tutorial on setting up a distributed "
             "Redis cluster, covering replication, sharding, failover and monitoring. "
             "Include config snippets and failure scenarios.", 4096, 6)
    print("VERDICT:", "DETERMINISTIC" if (e1 == 1 and e2 == 1) else f"NONDETERMINISTIC (E1={e1}, E2={e2})")
