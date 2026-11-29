"""LoRA fine-tune of a small chat model on your own conversations.

Setup:  pip install torch transformers peft datasets accelerate
Data:   data/train.jsonl and data/val.jsonl, one conversation per line:
        {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
Usage:  python train_lora.py            (CPU works for a 0.5B model and small data, but slowly; a GPU is much faster)
Output: ./adapter  (a few MB). Compare base vs adapted answers with compare.py.
"""
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
HERE = Path(__file__).parent
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
model.print_trainable_parameters()


def load(name):
    rows = [json.loads(l) for l in (HERE / "data" / name).read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [tok.apply_chat_template(r["messages"], tokenize=False) for r in rows]
    return Dataset.from_dict({"text": texts}).map(lambda b: tok(b["text"], truncation=True, max_length=512), batched=True, remove_columns=["text"])


train, val = load("train.jsonl"), load("val.jsonl")
args = TrainingArguments(
    output_dir=str(HERE / "runs"),
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="no",
    report_to=[],
)
Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()
model.save_pretrained(str(HERE / "adapter"))
print("saved adapter to", HERE / "adapter")
