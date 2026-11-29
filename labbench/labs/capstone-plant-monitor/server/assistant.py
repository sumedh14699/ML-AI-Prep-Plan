"""Plant assistant: a local LLM with read-only tools over plants.db and the plant-care notes.

Usage:  python assistant.py "How is my basil doing?"
"""
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent


def pick_model(prefer=("llama3.2:1b", "qwen2.5:1.5b", "llama3.2:3b", "qwen2.5:7b"), embed=False):
    """Use a preferred model if installed, otherwise the smallest suitable one."""
    models = requests.get("http://127.0.0.1:11434/api/tags", timeout=5).json().get("models", [])
    names = {m["name"]: m.get("size", 0) for m in models if ("embed" in m["name"]) == embed}
    for p in prefer:
        if p in names:
            return p
    if not names:
        raise SystemExit("No suitable Ollama model installed. Run: ollama pull " + ("nomic-embed-text" if embed else "llama3.2:1b"))
    return min(names, key=names.get)

MODEL = pick_model(("qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b", "llama3.1:8b"))
DB = sqlite3.connect(HERE / "plants.db")
NOTES = (HERE.parent / "docs" / "plant-care.md").read_text(encoding="utf-8")


def get_latest(device: str = "zone1") -> str:
    row = DB.execute("SELECT ts, soil, temperature, humidity FROM readings WHERE device=? ORDER BY seq DESC LIMIT 1", (device,)).fetchone()
    if not row:
        return "no readings yet"
    age = int(time.time()) - row[0]
    return json.dumps({"soil_pct": row[1], "temperature_c": row[2], "humidity_pct": row[3], "age_seconds": age})


def get_history(hours: float = 24, device: str = "zone1") -> str:
    since = int(time.time() - float(hours) * 3600)
    r = DB.execute("SELECT MIN(soil), MAX(soil), AVG(soil), MIN(temperature), MAX(temperature), SUM(watered_ms>0) FROM readings WHERE device=? AND ts>=?", (device, since)).fetchone()
    keys = ["soil_min", "soil_max", "soil_avg", "temp_min", "temp_max", "waterings"]
    return json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in zip(keys, r)})


def search_notes(query: str) -> str:
    words = set(re.findall(r"[a-z]+", query.lower()))
    paras = [p for p in NOTES.split("\n\n") if p.strip()]
    best = sorted(paras, key=lambda p: -len(words & set(re.findall(r"[a-z]+", p.lower()))))[:2]
    return "\n\n".join(best)


TOOLS = {"get_latest": get_latest, "get_history": get_history, "search_notes": search_notes}
SCHEMA = [
    {"type": "function", "function": {"name": "get_latest", "description": "Latest sensor reading for a device", "parameters": {"type": "object", "properties": {"device": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "get_history", "description": "Summary of the last N hours", "parameters": {"type": "object", "properties": {"hours": {"type": "number"}, "device": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "search_notes", "description": "Search the plant-care notes", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]


def ask(question):
    msgs = [
        {"role": "system", "content": "You are a greenhouse assistant. Use tools for any numbers and cite them with their age. Use the notes for advice. Never invent readings. You cannot control the pump."},
        {"role": "user", "content": question},
    ]
    for _ in range(5):
        m = requests.post("http://127.0.0.1:11434/api/chat", json={"model": MODEL, "messages": msgs, "tools": SCHEMA, "stream": False, "options": {"temperature": 0}}, timeout=300).json()["message"]
        msgs.append(m)
        if not m.get("tool_calls"):
            return m["content"]
        for call in m["tool_calls"]:
            fn = TOOLS.get(call["function"]["name"])
            out = fn(**call["function"]["arguments"]) if fn else "unknown tool"
            print(f"  [tool] {call['function']['name']} -> {out[:120]}")
            msgs.append({"role": "tool", "content": out})
    return "Stopped after 5 steps."


if __name__ == "__main__":
    print(ask(" ".join(sys.argv[1:]) or "How is my basil doing?"))
