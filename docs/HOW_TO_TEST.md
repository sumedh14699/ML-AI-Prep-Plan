# How to test LabBench

Everything below is run from the project folder (`labbench`) in PowerShell unless noted. Part 1 needs only a browser. Parts 2 and 3 are optional.

## Part 1: Quick manual check (about 10 minutes)

### Start the app

```powershell
.\scripts\setup.ps1      # first time only (needs Node 20+)
.\scripts\run.ps1        # opens http://localhost:5173
```

If port 5173 is already in use, the app is probably already running: just open the URL.

### Walk through these

1. **Home and Roadmap**: open both. Press `Ctrl+K` and search for a lesson name; pick a result.
2. **One whole lesson**, e.g. *Knowledge distillation* (Track 3):
   - Step through the diagram with the next/previous controls.
   - Press **Run** on the code cell. The first run shows "Loading Python…" and downloads the Python runtime once (needs internet, about 10 MB). Expect three printed accuracy lines (about 0.905, 0.831, 0.844).
   - Move the sliders in the **Try it live** playground. The numbers and chart should change immediately.
   - Open **Break it**, answer the quiz, and expand the **Practice** section at the bottom (multiple choice, calculation, put-in-order, spot-the-bug, true/false). The mastery bar should fill as you answer.
3. **Predict gate**: open *Derivatives and gradients*. **Run** is disabled until you type a guess in the "Your guess unlocks Run" box. After that it prints `numeric : 24.0` and `analytic: 24.0`.
4. **Background Python (worker)**: open *Reading and reproducing a research paper* and run the dropout cell (it takes up to about a minute).
   - While it runs, scroll the page or move a slider: the page must stay responsive.
   - Press **■ Stop** mid-run: the output says the Python session was restarted. Run any other cell afterwards: it works again.
5. **Microcontroller simulator**: open *Microcontrollers and GPIO*, press **Flash** on the blink example. The virtual LED should blink and the logic trace should appear.
6. **Doctor page** (in the top navigation): the in-browser Python line should say it is ready. Server and Ollama lines show "not running" unless you started them (Part 2).
7. **Study tools**: open Flashcards, Glossary and the Placement quiz once each. Answers you give in lesson quizzes should show up as flashcards.
8. **Persistence**: reload the page. Your quiz progress and notes should still be there (they are stored in the browser).

### What a pass looks like

- No red error screen on any page. If a lesson ever shows "something went wrong", note its name.
- Every lesson has at least one playground or runnable cell, a diagram, a quiz and an "Innovate" challenge.
- Code cells finish with output, or with a clear message (for example about a missing package), never a blank failure.

## Part 2: Optional local server and Ollama

The server runs cells marked **Code · local server** (PyTorch, ONNX and similar) and the demo APIs.

```powershell
.\scripts\setup-server.ps1          # Python venv with the core packages
.\scripts\setup-server.ps1 -Extra   # optional: torch, transformers, YOLO, Whisper (several GB)
.\scripts\server.ps1                # http://127.0.0.1:8765, local only
```

Then:

1. Open the **Doctor** page: the server line should turn green.
2. Open *The transformer, and a tiny GPT from scratch* and run the second cell ("local server"). It should print a parameter count and a logits shape.
3. Open *Deployment* and run the ONNX export cell.

Cells that need Ollama, an MQTT broker or the large optional packages print a short message saying what to install; that is expected, not a bug.

For local LLM features install Ollama (ollama.com), then:

```powershell
ollama pull llama3.2:1b
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

Then try *Build a local chatbot* and *RAG* and the **Tutor** box under any lesson.

## Part 3: Automated checks

From `apps\web`:

```powershell
cd apps\web
npx tsc --noEmit        # type check: expect no output
npx vitest run          # expect: 331 tests passed
npx vite build          # expect: "built in ..." with no errors
```

From `apps\server`:

```powershell
cd ..\server
.\.venv\Scripts\python.exe -m pytest -q     # expect: 8 passed
```

What the 331 tests cover: every lesson's frontmatter, required blocks (diagram, interactive block, break-it, quiz, innovate), that every component used exists, that prerequisites exist, and that every practice question has valid answer indices and a good mix of answers.

## Part 4: Running every code cell (optional, thorough)

To check that all browser Python cells still run in the real runtime, open each lesson, press **Run** on each non-server cell, and look for output without a traceback. Cells with a predict box need a guess typed first. To run them outside the browser, extract the `code={...}` blocks from `content/**/index.mdx` and run them in the server venv with `MPLBACKEND=Agg`; apart from the ones needing Ollama, MQTT or the large optional packages, all of them should finish without errors.

## If something fails

| Symptom | Likely cause and fix |
|---|---|
| "Could not download the Python runtime" | No internet on first run. Connect once; the browser caches it afterwards. |
| Code cell says it is not available in-browser | That package only exists on the server. Start the server (Part 2). |
| "The local LabBench server is not running" | Run `.\scripts\server.ps1`, then check the Doctor page. |
| Port 5173 or 8765 in use | Another copy is running. Use it, or stop it and start again. |
| A lesson shows an error screen | Note the lesson name and what you clicked; that is a bug to report. |
| Progress vanished | Browser site data was cleared (progress lives in the browser). |

## Things that are not bugs

- Playground numbers are simplified models for teaching (for example the batching, cost and compute estimates), not measurements of real hardware.
- Pyodide (browser Python) is slower than normal Python; a few cells take 20 to 60 seconds.
- **■ Stop** restarts Python, so variables from earlier cells are gone.
