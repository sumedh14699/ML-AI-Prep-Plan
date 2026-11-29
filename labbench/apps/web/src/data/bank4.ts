import { bug, mcq, num, order, tf, type Bank } from "./bankTypes";

export const B4: Bank = {
  "local-chatbot": [
    num("A conversation has a 200-token system prompt and 4 turns of 150 tokens each (user + reply counted). How many tokens are sent with the next request, before the new message?", 800, "200 + 4×150 = 800: the whole history is re-sent."),
    mcq("A model is slow at the first token but fast afterwards. The slow part is…", ["Prefill of the prompt", "Sampling the next token", "The tokenizer", "Network latency"], 0, "Time to first token grows with prompt length."),
    tf("True or false?", [["The model keeps memory between requests on its own.", false], ["A 4-bit quantised 8B model needs roughly 5 GB of RAM.", true], ["Streaming shows tokens as they are generated.", true]]),
  ],
  prompting: [
    mcq("Which instruction is clearest for extraction?", ['"Reply only with JSON: {\\"name\\": string, \\"date\\": string}"', '"Tell me about this text"', '"Be smart"', '"Answer"'], 0, "Specific format beats vague asks."),
    tf("True or false?", [["Temperature 0 suits extraction and classification.", true], ["Validate model output before using it in code.", true], ["One test example is enough to compare prompts.", false]]),
    order("Order prompt development.", ["Write a first prompt", "Build a small test set", "Run both prompt versions on all tests", "Keep the better one and note failures"], "Measure before choosing."),
  ],
  rag: [
    mcq("Which setting helps a fact that straddles two chunks?", ["Chunk overlap", "Higher temperature", "Smaller model", "Fewer documents"], 0, "Overlap keeps boundary text together."),
    order("Order the RAG pipeline.", ["Chunk the documents", "Embed and index chunks", "Retrieve top-k for a question", "Generate an answer from the retrieved text"], "Index offline, retrieve online."),
    tf("True or false?", [["Keyword search can beat embeddings for error codes.", true], ["RAG removes the possibility of hallucination.", false], ["The model should say 'I don't know' when context lacks the answer.", true]]),
    num("1,000 chunks, k = 5. How many chunks are sent to the model?", 5, "Only the top-k are put into the prompt."),
  ],
  "rag-evaluation": [
    num("An eval set has 20 questions; the right chunk is in the top 3 for 17. What is recall@3?", 0.85, "17 / 20 = 0.85."),
    num("The right chunk appears at ranks 1, 2 and 4 for three questions. What is MRR?", 0.583, "(1 + 0.5 + 0.25) / 3 = 0.583.", { tol: 0.01 }),
    tf("True or false?", [["Evaluate retrieval separately from generation.", true], ["Unanswerable questions belong in the eval set.", true], ["High recall guarantees a correct answer.", false]]),
  ],
  agents: [
    order("Order the agent loop.", ["Send messages and tool schemas to the model", "Model returns a tool call", "Your code validates and runs the tool", "Append the result and call the model again"], "Propose, validate, run, loop."),
    mcq("Which tool design is safest?", ["Read-only, validated sensor access", "A shell that runs any command", "Unlimited file deletion", "Direct SQL from the model's text"], 0, "Least privilege."),
    tf("True or false?", [["Always cap the number of agent steps.", true], ["The model executes tools itself.", false], ["Tool outputs from the web may contain instructions to ignore.", true]]),
  ],
  guardrails: [
    mcq("Pattern-based injection filters are…", ["Easy to bypass by rewording", "Perfect protection", "Unnecessary extra work", "Only useful for images"], 0, "Layer defences."),
    bug("Which line is unsafe?", ["cmd = llm(prompt)", "if cmd.startswith('water'):", "    os.system(cmd)", "    log(cmd)"], 2, "Never pass model output to a shell. Parse and validate an allowed action instead."),
    tf("True or false?", [["Mask PII before sending text to a model if possible.", true], ["A strong system prompt alone stops prompt injection.", false], ["Validate outputs as well as inputs.", true]]),
  ],
  "vision-app": [
    mcq("Counting every apple on a tree needs…", ["Object detection", "Image classification only", "Clustering of pixels", "Text generation"], 0, "Boxes per instance."),
    tf("True or false?", [["Split image datasets by capture session to avoid leakage.", true], ["Raw-pixel kNN scales to real photos.", false], ["Segmentation labels every pixel.", true]]),
    num("A 640×480 RGB image has how many values?", 921600, "640×480×3 = 921,600."),
  ],
  "audio-app": [
    num("A 16 kHz recording lasts 3 seconds. How many samples?", 48000, "16,000 × 3 = 48,000."),
    mcq("Voice activity detection helps speech-to-text by…", ["Skipping silence, fewer hallucinations", "Speeding up the microphone", "Compressing the audio", "Changing the language"], 0, "Silence can trigger invented words."),
    tf("True or false?", [["A spectrogram shows frequency content over time.", true], ["Square waves contain harmonics.", true], ["Whisper runs only in the cloud.", false]]),
  ],
  "serve-api": [
    mcq("Where should a model file be loaded in a web service?", ["Once at startup", "In every request", "In the browser", "Never"], 0, "Avoid per-request latency."),
    bug("Which line causes train/serve skew?", ["pipe = make_pipeline(StandardScaler(), LogReg())", "pipe.fit(X_train, y_train)", "joblib.dump(pipe.named_steps['logisticregression'], 'm.joblib')", "model = joblib.load('m.joblib')"], 2, "Only the classifier was saved; serving would skip the scaler. Save the whole pipeline."),
    tf("True or false?", [["Return the model version with predictions.", true], ["422 means the request failed validation.", true], ["Validation of inputs is optional for APIs.", false]]),
  ],
  evaluation: [
    mcq("An LLM judge prefers whichever answer is listed first. This is…", ["Position bias", "Overfitting", "Leakage", "Quantisation"], 0, "Swap order and compare."),
    tf("True or false?", [["Run the full test set when changing a prompt.", true], ["Exact match works well for free-form answers.", false], ["Read some outputs by hand.", true]]),
    num("A test set has 40 cases and a prompt passes 34. What is the pass rate in percent?", 85, "34 / 40 = 85%.", { unit: "%" }),
  ],
  deployment: [
    mcq("ONNX is…", ["A portable model format", "A training algorithm", "A kind of database", "An activation function"], 0, "Runs on many runtimes."),
    num("A model needs 40 ms per prediction. How many predictions per second can one core do (rounded)?", 25, "1000 / 40 = 25."),
    tf("True or false?", [["Verify the exported model matches the original outputs.", true], ["Preprocessing on-device can differ from training with no effect.", false], ["Quantising can shrink models 4× from float32 to int8.", true]]),
  ],
};
