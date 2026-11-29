# ML / AI Prep Plan: LabBench

An interactive learning platform for local machine learning, deep learning, AI applications and IoT: 109 lessons with clickable diagrams, playgrounds, runnable Python and quizzes.

**Live site:** https://sumedh14699.github.io/ML-AI-Prep-Plan/

## What works online, and what needs your own computer

| Works in the browser | Needs a local copy |
|---|---|
| All lessons, diagrams, playgrounds, quizzes and flashcards | "Code · local server" cells (PyTorch and others) |
| Python code cells and the MicroPython simulator (Pyodide, downloaded from a CDN on first run) | Ollama features: local chatbot, RAG answers, agents, tutor |

Progress and notes are stored in your own browser. Nothing is sent to a server by this site.

## Run it locally

See [labbench/README.md](labbench/README.md) for setup and [docs/HOW_TO_TEST.md](docs/HOW_TO_TEST.md) for how to test it.

## Layout

- `labbench/` the platform (web app, local server, lessons, starter projects)
- `docs/` curriculum, design decisions and testing guide
- `PLATFORM_PROMPT.md` the original specification
