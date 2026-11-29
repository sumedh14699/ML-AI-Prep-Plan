# LabBench

A local-first, interactive learning platform for machine learning, deep learning, AI applications and IoT. 109 lessons in 7 tracks. Every lesson has a clickable diagram (often step-through), at least one live playground or runnable code cell, a "break it" experiment, quizzes, an "innovate" challenge, and a Practice section of 4-5 extra challenges (multiple choice, calculations, put-in-order, spot-the-bug, true/false) with a mastery bar.

## Quick start (Windows)

```powershell
.\scripts\setup.ps1          # installs the web app (Node 20+)
.\scripts\run.ps1            # opens http://localhost:5173
```

Optional tier 2 (PyTorch/Ollama code cells, demo APIs):

```powershell
.\scripts\setup-server.ps1           # Python 3.10+ venv with core packages
.\scripts\setup-server.ps1 -Extra    # + torch, transformers, YOLO, Whisper, ... (several GB)
.\scripts\server.ps1                 # http://127.0.0.1:8765 (local only)
```

Local LLMs: install Ollama (ollama.com), then `ollama pull llama3.2:1b`, `ollama pull qwen2.5:1.5b` (tool calling) and `ollama pull nomic-embed-text` (RAG). Check everything on the in-app **Doctor** page. How to test the whole platform: `docs/HOW_TO_TEST.md`.

## Tiers

| Tier | Needs | Used by |
|---|---|---|
| 1 | A browser (first Python run downloads Pyodide from a CDN once; it runs in a background worker, so long cells never freeze the page and have a Stop button) | All playgrounds, NumPy/scikit-learn/matplotlib code cells, MicroPython simulator |
| 2 | Ollama and/or the local Python server | Chatbot, RAG answers, agents, tutor, "Code · local server" cells (PyTorch etc.) |
| 3 | Optional hardware (ESP32/Pico, sensors) | Hardware lessons and capstones; a simulator path is always included |

## What's inside

- **Tracks**: 0 Foundations (8), 1 Classical ML (20), 2 Deep Learning (23), 3 Training Craft & Innovation (12), 4 AI Applications (11), 5 IoT (30), 6 Capstones (5). Full list: `docs/CURRICULUM.md`.
- **~190 interactive components**: model trainer, neural-network playground, backprop step-through, CNN/attention/diffusion/GAN/RL visualizers, RAG pipeline, agent tracer, MicroPython board simulator with logic analyzer, circuit/ADC/PWM/bus/RTOS/MQTT simulators, TinyML pipeline, and generic calculators.
- **Navigation**: a "Lessons" menu listing all 109 lessons by track with progress ticks, a "Continue" button, recently visited lessons, an "On this page" outline with scroll tracking on wide screens, a reading-progress bar, previous/next at the top and bottom of every lesson, and keyboard shortcuts (`Ctrl+K` or `/` search, `[` and `]` previous/next lesson). Diagrams draw arrows between boxes.
- **App features**: roadmap (skill graph), "Which model?" decision center, experiment tracker, flashcards (spaced repetition), glossary, placement quiz, Ctrl+K search, local AI tutor, notes export, light/dark themes, environment doctor.
- **Starter projects** in `labs/` and a FastAPI server in `apps/server/`.

## Layout

```
apps/web       React + Vite app (components/labs = playgrounds, lib = ML maths, pages = app pages)
apps/server    FastAPI local server: /run (code cells), /doctor, /predict, /sim/telemetry
content/       Lessons: content/<track>/<lesson-id>/index.mdx
labs/          Runnable starter projects for apps, IoT and capstones
docs/          Plan, curriculum, decisions
scripts/       setup.ps1, run.ps1, setup-server.ps1, server.ps1
```

## Add a lesson

Create `content/<track>/<id>/index.mdx` with frontmatter `id, title, track, order, level, tier, est_minutes, prereqs, objectives`. Use any component registered in `apps/web/src/components/registry.ts`. Run the checks:

```powershell
cd apps\web; npm test; npm run build
```

`npm test` enforces the lesson contract (diagram, interactive block, break-it, quiz, innovate, valid prerequisites, known components).

## Safety notes

- The local server executes Python you send it. It listens on 127.0.0.1 only, rejects other origins/hosts and requires an `X-LabBench` header. Don't expose it to a network.
- Hardware lessons stay at low voltage. Never work on mains wiring.
- Progress, notes and experiments are stored in your browser's local storage on this machine.
