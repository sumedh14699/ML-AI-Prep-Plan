"""Compare the base model and the LoRA-adapted model on held-out prompts."""
import json
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
HERE = Path(__file__).parent
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE)
tuned = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE), str(HERE / "adapter"))


def reply(model, question):
    ids = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True, return_tensors="pt")
    out = model.generate(ids, max_new_tokens=120, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


for line in (HERE / "data" / "val.jsonl").read_text(encoding="utf-8").splitlines():
    msgs = json.loads(line)["messages"]
    q = msgs[0]["content"]
    print("Q:", q)
    print("  expected:", msgs[1]["content"])
    print("  base:    ", reply(base, q))
    print("  tuned:   ", reply(tuned, q))
    print()
