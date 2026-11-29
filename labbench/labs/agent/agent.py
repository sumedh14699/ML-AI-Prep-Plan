"""A small, safe tool-calling agent over Ollama.

Setup:  ollama pull qwen2.5:1.5b   (a model that supports tool calling)
Usage:  python agent.py "Read the temperature and convert it to Fahrenheit"
"""
import ast
import json
import operator as op
import sys

import requests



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
MAX_STEPS = 6
SENSORS = {"temperature": 24.5, "soil_moisture": 31, "humidity": 58}


def calculator(expression: str) -> str:
    """Safe arithmetic: parses the expression tree, no eval()."""
    ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg}

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / ** are allowed")

    if len(expression) > 200:
        raise ValueError("expression too long")
    return str(ev(ast.parse(expression, mode="eval").body))


def read_sensor(name: str) -> str:
    if name not in SENSORS:
        return f"unknown sensor; available: {', '.join(SENSORS)}"
    return json.dumps({name: SENSORS[name]})


def set_pump(seconds: int) -> str:
    seconds = int(seconds)
    if not 1 <= seconds <= 20:
        return "refused: pump time must be 1-20 seconds"
    if input(f"Agent wants to run the pump for {seconds}s. Type yes to allow: ").strip().lower() != "yes":
        return "refused by user"
    return f"pump ran for {seconds}s"


TOOLS = {"calculator": calculator, "read_sensor": read_sensor, "set_pump": set_pump}
SCHEMA = [
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "read_sensor", "description": "Read a greenhouse sensor: temperature, soil_moisture or humidity", "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}},
    {"type": "function", "function": {"name": "set_pump", "description": "Run the water pump for 1-20 seconds (asks the human first)", "parameters": {"type": "object", "properties": {"seconds": {"type": "integer"}}, "required": ["seconds"]}}},
]


def run(task):
    msgs = [{"role": "system", "content": "You manage a greenhouse. Use tools for facts and actions; never invent sensor values."}, {"role": "user", "content": task}]
    for step in range(MAX_STEPS):
        r = requests.post("http://127.0.0.1:11434/api/chat", json={"model": MODEL, "messages": msgs, "tools": SCHEMA, "stream": False, "options": {"temperature": 0}}, timeout=300)
        m = r.json()["message"]
        msgs.append(m)
        if not m.get("tool_calls"):
            print("\nANSWER:", m["content"])
            return
        for call in m["tool_calls"]:
            name, args = call["function"]["name"], call["function"]["arguments"]
            try:
                result = TOOLS[name](**args) if name in TOOLS else f"unknown tool {name}"
            except Exception as e:  # report tool errors back to the model
                result = f"tool error: {e}"
            print(f"step {step}: {name}({args}) -> {result}")
            msgs.append({"role": "tool", "content": result})
    print("Stopped: step limit reached.")


if __name__ == "__main__":
    run(" ".join(sys.argv[1:]) or "What's the soil moisture, and should I water?")
