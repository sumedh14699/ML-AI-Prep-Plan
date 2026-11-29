"""Streaming local chatbot over Ollama, with history trimming.

Usage:  python chat.py [model]        (default llama3.2:1b; run `ollama pull llama3.2:1b` first)
Commands: /reset  clears history,  /exit  quits.
"""
import json
import sys

import requests

OLLAMA = "http://127.0.0.1:11434/api/chat"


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

MODEL = sys.argv[1] if len(sys.argv) > 1 else pick_model()
SYSTEM = {"role": "system", "content": "You are a concise, friendly assistant. Answer in at most 5 sentences."}
MAX_CHARS = 12_000  # rough budget so the context window isn't exceeded (~3k tokens)


def trim(history):
    """Keep the system prompt and the most recent messages that fit the budget."""
    kept, total = [], 0
    for m in reversed(history):
        total += len(m["content"])
        if total > MAX_CHARS:
            break
        kept.append(m)
    return [SYSTEM] + list(reversed(kept))


def ask(history, text):
    history.append({"role": "user", "content": text})
    r = requests.post(OLLAMA, json={"model": MODEL, "messages": trim(history), "stream": True, "options": {"temperature": 0.6}}, stream=True, timeout=300)
    r.raise_for_status()
    reply = ""
    for line in r.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)
        piece = chunk.get("message", {}).get("content", "")
        print(piece, end="", flush=True)
        reply += piece
        if chunk.get("done"):
            tps = chunk["eval_count"] / (chunk["eval_duration"] / 1e9) if chunk.get("eval_duration") else 0
            print(f"\n[{chunk.get('eval_count', '?')} tokens, {tps:.1f} tok/s]")
    history.append({"role": "assistant", "content": reply})


def main():
    history = []
    print(f"Chatting with {MODEL}. /reset to clear, /exit to quit.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/exit":
            break
        if text == "/reset":
            history.clear()
            print("(history cleared)")
            continue
        if text:
            try:
                ask(history, text)
            except requests.ConnectionError:
                print("Ollama is not running. Start it, then try again.")


if __name__ == "__main__":
    main()
