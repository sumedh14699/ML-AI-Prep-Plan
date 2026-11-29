# LabBench starter projects

Runnable starting points for the hands-on lessons. Each folder has its own README. Use the server environment (`apps/server/.venv`) or your own virtual environment.

| Folder | Lesson | What it is |
|---|---|---|
| `local-chatbot/` | Track 4 · Build a local chatbot | Streaming terminal chatbot over Ollama with history trimming |
| `rag-app/` | Track 4 · RAG, Capstone 2 | Ingest a folder of PDFs/Markdown into LanceDB, ask cited questions |
| `agent/` | Track 4 · Agents | Tool-calling agent with safe tools and a step limit |
| `vision-yolo/` | Track 4 · Vision app, Capstone 3 | YOLO detection on images/webcam; fine-tuning notes |
| `whisper-audio/` | Track 4 · Audio app | Local speech-to-text with faster-whisper |
| `lora-finetune/` | Track 3 · LoRA | LoRA fine-tune of a small chat model on your JSONL data |
| `mqtt/` | Track 5 · MQTT | Mosquitto config, Python publisher/subscriber |
| `node-red/` | Track 5 · Node-RED | Importable greenhouse flow |
| `tinyml-gesture/` | Track 5 · TinyML | Train a gesture model, quantize, export a C header |
| `predictive-maintenance/` | Capstone 4 | Vibration data generator, features and detectors |
| `capstone-plant-monitor/` | Capstone 1 | ESP32 firmware + ingest service + assistant |

Run any Python file with:

```powershell
..\apps\server\.venv\Scripts\python.exe <file>.py
```

Some folders need extra packages (see their README) and Ollama (`ollama pull llama3.2:1b`, `ollama pull nomic-embed-text`, `ollama pull qwen2.5:1.5b`).
