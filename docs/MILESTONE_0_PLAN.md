# Milestone 0: Architecture Plan for LabBench

Status: **all milestones (M1–M8) implemented.** See `labbench/README.md` for how to run it, `CURRICULUM.md` for the 109 lessons and `DECISIONS.md` for what changed from this plan.

## 1. Architecture

```
Browser (React + TS + Vite)
 ├─ Lesson renderer (MDX blocks: Diagram, Playground, CodeCell, Quiz, Challenge, BreakIt)
 ├─ Diagram engine: React Flow (interactive), Mermaid (static), D3/visx (data), Three.js (3D, later)
 ├─ In-browser compute (tier 1, zero install)
 │    Pyodide (NumPy, pandas, scikit-learn) · TF.js / ONNX Runtime Web · transformers.js
 ├─ Circuit + MCU simulator (tier 1): avr8js, rp2040js, custom circuit solver
 └─ Local storage: IndexedDB (progress, notes, flashcards), synced to SQLite via server when present
          │ HTTP / WebSocket (localhost only)
Local server (FastAPI, Python 3.11+)   (tier 2, heavy work, optional)
 ├─ Sandboxed code runner (subprocess + resource limits, no network by default)
 ├─ ML: PyTorch, scikit-learn, XGBoost/LightGBM, HF transformers/peft, ONNX export
 ├─ LLM bridge: Ollama / llama.cpp · Vector DB: LanceDB (RAG)
 ├─ Experiment tracker (SQLite) · Dataset/model cache with checksums
 └─ Environment doctor (Python, GPU, Ollama, serial ports)
Hardware (tier 3, optional): Web Serial / WebUSB for flashing real ESP32 / Pico / Arduino
```

**Key idea, three tiers.** Tier 1 works with nothing installed. Tier 2 unlocks heavy training and local LLMs. Tier 3 unlocks real hardware. A lesson declares which tier it needs and degrades gracefully, for example by offering a smaller in-browser version.

## 2. Folder Structure

```
labbench/
├─ apps/
│  ├─ web/            React app (routes, shell, progress, theme)
│  └─ server/         FastAPI (runner, ml, llm, tracker, doctor)
├─ packages/
│  ├─ ui/             shared components
│  ├─ diagrams/       DiagramFlow, DecisionTree, NetViz, CircuitView
│  └─ playgrounds/    DataLab, ModelTrainer, NNVisualizer, ArchBuilder, TrainingDynamics
├─ content/
│  ├─ track-0-foundations/ … track-6-capstones/
│  └─ <lesson>/index.mdx + lesson.yaml (objectives, prereqs, tier, time) + code/ + quiz.yaml
├─ labs/              starter projects for apps and IoT blueprints
├─ docs/              DECISIONS.md, CURRICULUM.md, this file
├─ scripts/           setup.ps1, run.ps1, ci-run-cells
└─ tests/             vitest, pytest, playwright
```

Lessons are data. Adding one means adding an MDX file plus a YAML file, with no code changes.

## 3. Lesson Contract (each lesson.yaml)

`id, title, track, level, prereqs[], tier (1|2|3), est_minutes, objectives[], concepts[], diagrams[], playgrounds[], datasets[], sources[]`

CI runs every code cell, validates the prerequisite graph for cycles, and checks that each lesson has at least one diagram, one runnable example, one "break it" and one quiz.

## 4. Delivery Order and Verification

| M | Deliverable | How you verify |
|---|---|---|
| 1 | App shell, MDX renderer, progress, code cell, diagram block, sample lesson "Linear regression" | `run.ps1`, then complete the lesson end to end |
| 2 | Playground kit | Train a model with sliders and watch live curves |
| 3 | Track 1 + Decision Center v1 | Answer the flowchart and get a recommendation |
| 4 | Track 2 deep learning, from-scratch builds | Animated backprop, tiny GPT runs |
| 5 | AI Application Studio | Chatbot, RAG and agent running locally |
| 6 | IoT levels 1–3 + simulator | Blink an LED and read a sensor in the simulator |
| 7 | IoT levels 4–7 + TinyML | MQTT dashboard, model deployed to simulated MCU |
| 8 | Innovation Lab, capstones, tutor, polish | Accessibility and e2e pass |

## 5. Risks

1. **Scope is very large.** Mitigation: ship Milestone 1 as a vertical slice, then add content continuously.
2. **Pyodide limits.** It has no PyTorch and is slow on large data. Mitigation: use the tier-2 server and keep in-lesson datasets small.
3. **Windows setup friction** (Python, GPU drivers, Ollama). Mitigation: `setup.ps1` plus the environment doctor page.
4. **Circuit simulation fidelity.** Real analog behavior is hard. Mitigation: use a simple DC/transient solver for teaching, and reuse avr8js and rp2040js for MCUs.
5. **Content accuracy and drift.** Mitigation: pin versions, run all cells in CI, cite sources in each lesson.
6. **Local code execution safety.** Mitigation: sandbox, resource limits, no network by default, and a warning before running imported notebooks.
7. **Web Serial works only in Chromium browsers.** Mitigation: document it and keep the simulator as the main path.
8. **Local LLM tutor quality on weak hardware.** Mitigation: make it optional, ground it in lesson text and label its output as fallible.

## 6. Open Questions (my recommended default in brackets)

1. GPU/NPU, RAM and disk space? [CPU-only, 16 GB RAM]
2. Browser-only first, or browser plus local Python server? [both, tiered as above]
3. Own any IoT hardware? [simulator-only, starter-kit list provided later]
4. Embedded language: Arduino C++ or MicroPython? [MicroPython first, C++ later]
5. Depth: practitioner or research-level? [practitioner with "Go deeper" layers]
6. Project name: keep "LabBench"? [yes]
7. Is a single-learner app enough, or do you want multi-user later? [single learner]
