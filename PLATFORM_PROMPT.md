# Master Prompt: Local-First Interactive Learning Platform for ML, Deep AI, AI Apps and IoT

> Paste everything below the line into Claude Code (or any coding agent) as the starting brief.
> Items marked **[ASSUMED]** are gaps I filled in. Change them if they don't fit you.

---

## 1. Role and Mission

You are a senior full-stack engineer, ML educator and instructional designer. Build **"LabBench"** (working name), a **local-first, interactive, example-driven learning platform**. It must teach me to:

1. **Train and build local ML models** (classical ML through deep learning), running on my own machine.
2. **Know which model or training approach to use when, and how to innovate on it** (modify architectures, losses, data pipelines, training recipes).
3. **Build real AI applications** (local LLM apps, RAG, agents, vision/audio apps, APIs, UIs).
4. **Understand how deep AI works internally** (neurons, backprop, CNNs, attention, transformers, diffusion, RL), seen visually and not only as formulas.
5. **Learn IoT end to end**: from materials and electronics basics to sensors, microcontrollers, networking and cloud/edge, up to major applications. This includes **TinyML**, which runs ML models on IoT devices.

Teaching style: **learn by doing, diagram-first, example-first.** Every concept follows this loop: **Intuition (diagram) → Interactive playground → Minimal code → Real example → Break it on purpose → Quiz or challenge → Extend or innovate.**

## 2. Learner Profile **[ASSUMED]**

- Single learner on a Windows 11 laptop or desktop. The GPU may be absent, so everything must work on CPU, and use a GPU or NPU if one is detected.
- Comfortable using a computer. Python knowledge is basic or unknown. Math may be rusty.
- Wants depth over time, with no lock-in to a paid cloud.
- Hence: a **diagnostic placement quiz**, adaptive pacing, and "math on demand" pop-ups (not a wall of math up front).

## 3. Product Principles

1. **Local-first and offline-capable.** There are no mandatory accounts, telemetry or cloud APIs. Optional cloud is opt-in only. Data and progress stay on disk.
2. **Show, don't tell.** Every lesson has at least one interactive diagram, simulation or live-running example. Plain text-only lessons are not allowed.
3. **Everything is runnable.** Each code example runs in-app (in the browser or a local kernel), with editable code, a Run button, and a "reset" button.
4. **Decision-oriented.** The platform teaches *when to use what*, not only *how*. Decision trees and comparison tables are first-class features.
5. **Progressive disclosure.** Beginner → Intermediate → Advanced layers on every topic. A "Go deeper" toggle reveals the math and internals.
6. **Safe and reproducible.** Fixed seeds, pinned dependencies, and a one-command setup script.

## 4. Recommended Architecture **[ASSUMED, justify or improve it]**

**Frontend:** React + TypeScript + Vite, Tailwind, shadcn/ui, React Router, Zustand.
**Diagrams and visuals:**
- React Flow for flowcharts, pipelines and architecture builders
- Mermaid for static flow/sequence diagrams inside markdown
- D3 / visx / Recharts / Plotly for data and loss curves
- Three.js (optional) for 3D (embedding spaces, loss landscapes)
- Excalidraw-style whiteboard for the learner's own notes
**In-browser compute (zero install for most lessons):**
- Pyodide (Python/NumPy/scikit-learn/pandas in WASM)
- TensorFlow.js and ONNX Runtime Web (WebGPU/WASM) for neural nets
- WebLLM / transformers.js for small local LLMs in the browser
**Local backend (for heavy work):** Python 3.11+ FastAPI service with:
- Jupyter kernel gateway or a sandboxed code-runner
- PyTorch, scikit-learn, XGBoost/LightGBM, Hugging Face (transformers, datasets, peft), ONNX export
- Ollama or llama.cpp bridge for local LLMs, plus a local vector DB (Chroma or LanceDB) for RAG
- SQLite for progress, notes, experiment tracking (or MLflow local)
**Hardware bridge (IoT):** Web Serial / WebUSB / WebBluetooth for flashing and talking to real boards, plus a built-in **circuit and microcontroller simulator** (embed Wokwi-style simulation, or implement a simple one with avr8js / rp2040js) so the learner can start with no hardware.
**Packaging:** `setup.ps1` for one-command setup on Windows, a `docker-compose` option, and a README with troubleshooting.

Ask me before committing to a stack only if there is a real blocker. Otherwise proceed with these defaults and record the decisions in `docs/DECISIONS.md`.

## 5. Core Platform Features

### 5.1 Learning engine
- Learning paths (tracks) with prerequisites graph, shown as an **interactive skill tree/roadmap map**.
- Lessons built from **blocks**: Diagram, Playground, Code cell, Explain-it-3-ways (ELI5 / practitioner / math), Quiz, Challenge, "Break it" experiment, Reflection prompt.
- Spaced repetition flashcards auto-generated from each lesson.
- Progress, streaks, mastery per concept, and a "what to learn next" recommender.
- Searchable glossary where every term links to a diagram or example.
- Personal notebook and bookmarks; export notes as Markdown.

### 5.2 Interactive playgrounds (the heart of the product)
Build these reusable components first, then reuse them across lessons:
- **Data playground:** upload CSV or pick built-in datasets, plot, clean, split, with live feedback on leakage and imbalance.
- **Model trainer UI:** pick a model, tune hyperparameters with sliders, watch live loss and metric curves, decision boundaries and confusion matrices.
- **Neural network visualizer:** draw a network, watch forward pass, activations and gradients flow animate step by step (TensorFlow-Playground-style, but extended to CNN, RNN and attention).
- **Architecture builder:** drag-and-drop layers (React Flow), auto-compute shapes and parameter counts, export to PyTorch code.
- **Attention and transformer explorer:** token-by-token attention heatmaps, KV-cache animation, sampling controls (temperature, top-k, top-p) on a real small model.
- **Training-dynamics lab:** show overfitting/underfitting, learning-rate effects, batch size, regularization, optimizers racing on a loss landscape.
- **Experiment tracker:** compare runs side by side, with configs, metrics and seeds.
- **Pipeline/flowchart builder** for ML and AI-app pipelines (data → features → model → eval → deploy).
- **Circuit and IoT simulator** (see section 7).

### 5.3 "Which model, when?" Decision Center
A dedicated section with:
- An **interactive decision flowchart**: answer questions (data type, size, labels available, interpretability, latency, hardware, budget) and it recommends model families with reasons and links to lessons.
- A **comparison matrix** (strengths, weaknesses, data needs, compute, typical failure modes) for: linear/logistic regression, trees, random forest, gradient boosting, SVM, kNN, naive Bayes, clustering, PCA/UMAP, anomaly detection, MLP, CNN, RNN/LSTM, transformers, autoencoders/VAEs, GANs, diffusion, GNNs, RL, time-series models, recommender systems.
- **"Same problem, five models"** labs: run several models on one dataset and compare accuracy, speed, size and explainability.
- **Failure-mode gallery:** common mistakes (leakage, wrong metric, class imbalance, distribution shift) with a reproducible bad example and the fix.

### 5.4 Innovation Lab
Teach how to go beyond using models to *changing* them:
- Guided "modify the model" exercises: custom loss, new layer, different attention variant, new augmentation, curriculum learning, distillation, quantization, pruning, LoRA/QLoRA fine-tuning, and ablation studies.
- A **research-to-code** workflow: read a paper summary → diagram it → implement a minimal version → reproduce a result.
- **Ablation and hypothesis tracker:** state hypothesis → change one thing → run → record result.
- Idea prompts ("what if you replaced X with Y?") and a template for writing up a mini-paper.

### 5.5 AI Application Studio
Hands-on tracks for building apps, each ending in a working local project:
1. **Local chatbot** (Ollama/llama.cpp), covering prompts, system prompts, sampling, streaming.
2. **RAG app** over my own documents: chunking, embeddings, vector search, reranking, evaluation, with an interactive diagram of each step.
3. **Tool-using agent**: function calling, planning loops, memory, guardrails, with a visual trace viewer.
4. **Vision app:** classification/detection (YOLO) with a webcam.
5. **Audio app:** local speech-to-text (Whisper) and text-to-speech.
6. **Fine-tune and serve** your own small model behind a FastAPI endpoint with a simple UI.
7. **Evaluate and monitor:** test sets, LLM-as-judge pitfalls, latency/cost dashboards.
8. **Deploy:** ONNX/quantized export, packaging as a desktop or web app, and edge deployment.

Each project ships with starter code, a flowchart of the architecture, a test checklist and stretch goals.

## 6. Curriculum (build content in this order)

**Track 0: Foundations on demand**
Python for ML, NumPy/Pandas, plotting, linear algebra intuition (vectors, matrices as transformations), probability and statistics essentials, calculus intuition (gradients as "slope arrows"), and the developer toolkit (venv, Git, notebooks). All of it is interactive (for example, drag vectors, watch matrices warp a grid).

**Track 1: Classical ML**
ML problem types, the full pipeline, train/val/test splits, cross-validation, metrics (accuracy, precision/recall, F1, ROC/PR, RMSE), bias-variance, regularization, feature engineering, linear/logistic regression, trees, ensembles, SVM, kNN, clustering, dimensionality reduction, anomaly detection, time series basics, hyperparameter tuning, explainability (SHAP, permutation importance).

**Track 2: Deep Learning, how it actually works**
Perceptron → MLP → backpropagation (animated, then built from scratch in NumPy) → optimizers → initialization/normalization → CNNs (filters visualized) → RNN/LSTM/GRU → attention → transformers (build a tiny GPT from scratch) → embeddings → autoencoders/VAEs → GANs → diffusion → graph networks → reinforcement learning (Q-learning to policy gradients/PPO) → self-supervised and contrastive learning → scaling laws, tokenization, LLM training stages (pretraining, SFT, RLHF/DPO), inference tricks (KV cache, quantization, speculative decoding), interpretability basics.

**Track 3: Training Craft and Innovation**
Data-centric AI, augmentation, transfer learning, fine-tuning, PEFT/LoRA, distillation, quantization and pruning, mixed precision, debugging training (loss not decreasing, NaNs, overfitting), reproducibility, experiment design, ablations, reading and reproducing papers, responsible AI (bias, privacy, safety).

**Track 4: AI Application Building**: section 5.5.

**Track 5: IoT**: section 7.

**Track 6: Capstones**: section 9.

Provide for each lesson: learning objectives, prerequisites, estimated time, key diagrams, the interactive component(s), the code example, the quiz and the "break it" experiment. Write a `docs/CURRICULUM.md` listing all lessons before building content.

## 7. IoT Track: From Materials to Major Applications

**Level 1: Physical foundations**
- Matter and materials: conductors, insulators, semiconductors, how doping makes diodes and transistors (interactive atomic/band-gap visual).
- Electricity basics: voltage, current, resistance, Ohm's law, power, series/parallel (live circuit simulator with sliders), capacitors, inductors, AC vs DC.
- Components: resistors, LEDs, diodes, transistors/MOSFETs, relays, op-amps, regulators, how to read datasheets and color codes.
- Breadboarding, soldering, multimeter use, and **safety** (clearly flagged lessons on mains voltage, LiPo batteries, ESD).
- Digital logic: gates, ADC/DAC, PWM, clocks.

**Level 2: Sensors and actuators**
Temperature, humidity, light, distance (ultrasonic/ToF), IMU, GPS, gas, camera, microphone; motors, servos, steppers, displays. Include signal conditioning, noise and calibration. Each has a "how it physically works" animation.

**Level 3: Microcontrollers and embedded programming**
Arduino/ESP32/Raspberry Pi Pico (C++/MicroPython/Arduino framework), GPIO, interrupts, timers, I2C/SPI/UART, power and sleep modes, RTOS basics, and debugging. Run in the simulator first, then flash a real board.

**Level 4: Connectivity and protocols**
Wi-Fi, BLE, LoRa/LoRaWAN, Zigbee/Thread/Matter, cellular (NB-IoT), MQTT, HTTP/CoAP, WebSockets, and OSI/TCP-IP basics shown as animated packet flows. Build a local **MQTT broker (Mosquitto)** and dashboard.

**Level 5: Data, cloud, and edge**
IoT architecture flowchart (device → gateway → broker → stream → storage → dashboard → action), time-series DBs (InfluxDB/SQLite), Node-RED flows, Grafana-style dashboards, OTA updates, device provisioning, and fleet management.

**Level 6: Intelligent IoT (where ML meets hardware)**
**TinyML**: collect sensor data → train → quantize → deploy to ESP32/Pico (TensorFlow Lite Micro / Edge Impulse-style workflow). Anomaly detection, keyword spotting, gesture recognition, predictive maintenance, and edge-vs-cloud inference trade-offs.

**Level 7: Security, reliability, power, and product**
Device identity, TLS, secure boot, threat modeling, power budgeting and battery life math, enclosure/PCB basics (intro to KiCad), certification awareness, cost/BOM, and scaling to production.

**Major application blueprints** (each with architecture diagram, BOM, wiring diagram, code, and ML angle):
Smart home, environmental/air-quality monitoring, smart agriculture, predictive maintenance, wearable health monitor, asset tracking, smart energy metering, robotics/drone basics, and a computer-vision edge camera.

Provide a **shopping list** (starter kit under about USD 50 and an expanded kit) and make sure that every lesson also works **simulator-only**.

## 8. Visual and UX Requirements

- **Diagram types to support:** flowcharts, pipelines, decision trees, architecture/block diagrams, sequence diagrams, state machines, computation graphs, circuit schematics, wiring diagrams, timelines, comparison matrices, concept maps/mind maps, and animated data-flow.
- Every diagram is **clickable**: clicking a node opens its explanation, the code and a related playground.
- Step-through animation with play/pause/scrub, and "predict then reveal" mode (ask me to guess the output before it runs).
- Dark and light themes, keyboard navigation, accessibility (WCAG AA, alt text, no color-only encoding), responsive layout, and a focus mode.
- A **home dashboard**: continue where I left off, daily goal, roadmap map, recent experiments, and recommended next lesson.
- Command palette (Ctrl+K) for search and navigation.

## 9. Capstone Projects **[ASSUMED]**

Choose-your-own, with templates:
1. **Smart plant monitor:** sensor + TinyML anomaly detection + dashboard + a local LLM that answers "how is my plant?"
2. **Private document assistant:** a fully local RAG app with evaluation.
3. **Custom-trained vision model** deployed to an edge device and a web app.
4. **Predictive-maintenance system:** vibration data → model → alerts.
5. **Research mini-project:** modify an existing architecture, run ablations and write it up.

Each capstone has a rubric, a milestone checklist and a showcase page.

## 10. Assessment and Feedback

- Auto-graded coding challenges (tests run locally) with hints (3 levels) and a solution reveal.
- Concept quizzes (multiple choice, predict-the-output, order-the-steps, label-the-diagram, spot-the-bug).
- "Teach it back" prompts where a local LLM tutor gives feedback on my explanation (optional, clearly labeled as AI-generated and fallible).
- An in-app **AI tutor** (local model) that is grounded in the lesson content and cites the section it used, and refuses to guess when unsure.
- Mastery tracking per concept, with periodic review prompts.

## 11. Content Quality Rules

- Never invent facts, APIs or benchmark numbers. Pin library versions and test every code example in CI.
- Cite sources (papers, docs) in a "Further reading" block for each lesson.
- Explain *why*, then *how*, then *when not to use it*.
- Use small, fast datasets (runs in under 60 seconds on CPU) for in-lesson examples. Offer an optional "scale up" version.
- Keep a consistent visual language: one color per concept type (data, model, loss, hardware, network).

## 12. Engineering Requirements

- Monorepo layout: `apps/web`, `apps/server`, `content/` (lessons as MDX + YAML metadata), `packages/ui`, `packages/diagrams`, `labs/` (notebooks and starter projects), `docs/`.
- Content is **data-driven**: adding a lesson means adding an MDX file, with no code changes.
- Testing: unit tests (Vitest/pytest), component tests, e2e (Playwright), and CI that executes every code cell.
- Sandboxed code execution (resource limits, no network by default), plus a clear warning before running imported notebooks.
- Performance: lazy-load heavy libraries, cache models and datasets locally with checksums, and show download sizes before fetching anything large.
- Provide `setup.ps1`, `run.ps1`, `README.md`, `CONTRIBUTING.md`, and an in-app "environment doctor" page that checks Python, GPU, Ollama, serial-port access, and so on, with fix suggestions.

## 13. Delivery Plan (work in milestones, and stop for my review after each)

0. **Plan:** reply with a proposed architecture, the folder structure, the lesson list, risks and open questions. **Wait for my approval.**
1. **Skeleton:** app shell, routing, MDX lesson renderer, progress storage, theme, the diagram and code-cell components, plus one complete sample lesson ("Linear regression") that shows the full loop.
2. **Playground kit:** data playground, model trainer, neural-net visualizer, experiment tracker.
3. **Track 1 + Decision Center v1.**
4. **Track 2 (deep learning)** including the from-scratch builds.
5. **AI Application Studio** (chatbot → RAG → agent).
6. **IoT Levels 1–3** with the circuit and microcontroller simulator.
7. **IoT Levels 4–7 + TinyML.**
8. **Innovation Lab, capstones, tutor, polish, accessibility pass.**

For each milestone, give: what was built, how to run it, what to verify, screenshots or a demo path, and known gaps.

## 14. Definition of Done (for any lesson)

- Has learning objectives, at least one interactive diagram, a runnable example, a "break it" experiment, a quiz or challenge, and a stretch/innovation prompt.
- Runs offline after the initial content download, and works on CPU.
- Code cells pass in CI. Accessibility checks pass.
- A new learner can finish it in the stated time without outside help.

## 15. Open Questions for Me (ask only what's blocking, and give your recommended default)

1. GPU/NPU available? RAM and disk space? (Default: assume CPU-only, 16 GB RAM.)
2. Prefer browser-only for the first release, or browser + a local Python server? (Default: browser + local Python server.)
3. Do I have any IoT hardware yet, or should I start simulator-only? (Default: simulator-only, with a starter-kit list.)
4. Is there a preferred language for embedded code: Arduino C++ or MicroPython? (Default: both, with MicroPython first.)
5. Target depth: practitioner or research-level? (Default: practitioner, with "Go deeper" research layers.)

**Start now with Milestone 0 only.** Do not write application code until I approve the plan.
