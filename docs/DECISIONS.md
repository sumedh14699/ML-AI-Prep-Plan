# DECISIONS

| # | Decision | Reason | Status |
|---|---|---|---|
| D1 | React + TypeScript + Vite | Large ecosystem for diagrams and playgrounds | Built |
| D2 | MDX + YAML frontmatter for lessons | Content as data; adding a lesson needs no code | Built |
| D3 | React Flow for interactive/step-through diagrams; custom SVG/canvas for labs | Clickable nodes; fast custom visuals | Built (Mermaid not needed) |
| D4 | Three-tier compute (browser, local server, hardware) | Works with zero install, scales up | Built |
| D5 | Pyodide for in-browser Python (numpy, pandas, scikit-learn, matplotlib) | Instant runnable code | Built (CDN on first use) |
| D6 | Own lightweight JS ML library (MLP with backprop/Adam, trees, forests, kNN, logistic regression, PCA, k-means) | Live training in playgrounds without heavy dependencies | Built (TF.js/ONNX Web not needed yet) |
| D7 | FastAPI local server, subprocess code runner with timeouts | PyTorch and other heavy packages | Built; localhost-only with origin/host checks and a custom header |
| D8 | Ollama for local LLMs and embeddings, called directly from the browser | Simple Windows install, CORS allows localhost | Built |
| D9 | MicroPython virtual board: Pyodide + fake machine/time/dht modules with virtual time, then replay | Hardware lessons without hardware, including interrupts and timers | Built (replaced avr8js/rp2040js idea) |
| D10 | Circuit lessons use analytical solvers per topology plus a NumPy nodal-analysis cell | Clear teaching value with far less complexity than a general SPICE engine | Built |
| D11 | Progress in browser localStorage (zustand persist) | Simple and private | Built (server sync not needed for a single learner) |
| D12 | Lazy-loaded lab components; lesson text via a Vite virtual module | Fast startup; search and tutor see all lesson text | Built |
| D13 | Contract tests for every lesson | Keeps 109 lessons consistent | Built (vitest) |
| D14 | CPU-only baseline | Unknown hardware | Built; GPU used automatically by PyTorch where present |
