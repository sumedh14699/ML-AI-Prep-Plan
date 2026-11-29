export interface DNodeQ {
  q: string;
  options: { label: string; next: string }[];
}
export interface DRec {
  rec: string;
  why: string;
  try: string[];
  avoid?: string;
  lessons: string[];
}
export type DTree = Record<string, DNodeQ | DRec>;

export const TREE: DTree = {
  start: {
    q: "What does your data look like?",
    options: [
      { label: "Rows and columns (tabular)", next: "tab_labels" },
      { label: "Images or video", next: "img_task" },
      { label: "Text or documents", next: "txt_task" },
      { label: "Signals over time (sensors, audio, sales)", next: "ts_task" },
      { label: "Decisions with rewards (game, control)", next: "rl" },
      { label: "Networks / relationships (graph)", next: "graph" },
    ],
  },
  tab_labels: {
    q: "Do you have the right answer (label) for past examples?",
    options: [
      { label: "Yes: predict a category", next: "tab_cls_size" },
      { label: "Yes: predict a number", next: "tab_reg_size" },
      { label: "No labels", next: "tab_unsup" },
    ],
  },
  tab_cls_size: {
    q: "How many labelled rows?",
    options: [
      { label: "Under ~1,000", next: "tab_small" },
      { label: "1,000 to ~1 million", next: "tab_gbm" },
      { label: "Must be fully explainable (credit, medical)", next: "tab_explain" },
    ],
  },
  tab_reg_size: {
    q: "How many labelled rows?",
    options: [
      { label: "Under ~1,000 or roughly linear", next: "tab_linreg" },
      { label: "More, with non-linear effects", next: "tab_gbm" },
    ],
  },
  tab_small: {
    rec: "Logistic regression, small decision trees, or kNN, with cross-validation",
    why: "Little data means simple models generalize best. Cross-validation gives a reliable score when a single test split would be tiny.",
    try: ["Logistic regression with feature engineering", "Decision tree with max depth 3–5", "kNN with scaled features"],
    avoid: "Deep neural networks: they will memorize a small dataset.",
    lessons: ["logistic-regression", "cross-validation", "decision-trees"],
  },
  tab_gbm: {
    rec: "Gradient-boosted trees (XGBoost, LightGBM, CatBoost)",
    why: "On tabular data, boosted trees win most benchmarks and competitions: they handle mixed feature types, non-linear effects and missing values with little tuning.",
    try: ["Start with a random forest baseline", "Then LightGBM with early stopping", "Tune learning rate and depth with random search"],
    avoid: "Jumping straight to neural nets; they rarely beat boosting on tables and need far more tuning.",
    lessons: ["gradient-boosting", "random-forests", "hyperparameter-tuning"],
  },
  tab_explain: {
    rec: "Logistic regression or a shallow decision tree (optionally explained with SHAP)",
    why: "Each prediction can be traced to a few readable weights or rules, which regulators and users can check.",
    try: ["Logistic regression with careful features", "Depth-3 tree", "Compare against boosting to see the accuracy cost"],
    lessons: ["logistic-regression", "explainability", "responsible-ai"],
  },
  tab_linreg: {
    rec: "Linear (ridge) regression, then try gradient boosting",
    why: "A linear model is the honest baseline and explains itself. Ridge adds stability when features are correlated.",
    try: ["Linear regression", "Polynomial features + ridge", "Gradient boosting if residuals show patterns"],
    lessons: ["linear-regression", "bias-variance", "gradient-boosting"],
  },
  tab_unsup: {
    q: "What do you want to find?",
    options: [
      { label: "Natural groups", next: "cluster" },
      { label: "Weird / rare rows", next: "anomaly" },
      { label: "A 2D picture or fewer columns", next: "dimred" },
    ],
  },
  cluster: { rec: "k-means (round clusters) or DBSCAN (any shape, finds noise)", why: "k-means is fast and simple when you can guess k; DBSCAN discovers k and leaves outliers unassigned.", try: ["Scale features first", "Elbow / silhouette to choose k", "Inspect cluster averages"], lessons: ["clustering"] },
  anomaly: { rec: "Isolation forest, z-scores, or kNN distance", why: "Anomalies are rare, so learn what normal looks like and flag what is far from it.", try: ["z-score per feature as a baseline", "Isolation forest for many features", "Validate on a few known anomalies"], lessons: ["anomaly-detection"] },
  dimred: { rec: "PCA (linear, fast), UMAP or t-SNE (for visualization)", why: "PCA keeps the most variance and is reversible; UMAP/t-SNE preserve neighbourhoods for plotting but distances between clusters are not meaningful.", try: ["PCA to 2 components", "UMAP for a picture of clusters"], lessons: ["pca-and-umap"] },
  img_task: {
    q: "What should the model do with images?",
    options: [
      { label: "Classify the whole image", next: "img_labels" },
      { label: "Find and box objects", next: "img_detect" },
      { label: "Generate new images", next: "img_gen" },
    ],
  },
  img_labels: {
    q: "How many labelled images per class?",
    options: [
      { label: "Under ~1,000", next: "img_transfer" },
      { label: "Many thousands", next: "img_cnn" },
    ],
  },
  img_transfer: { rec: "Transfer learning: fine-tune a pretrained CNN or ViT (e.g. ResNet, EfficientNet, MobileNet)", why: "Pretrained networks already know edges, textures and shapes. You only adapt the last layers, so a few hundred images can be enough.", try: ["Freeze the backbone, train the head", "Then unfreeze the last block with a small learning rate", "Strong augmentation"], lessons: ["transfer-learning", "augmentation", "cnns"] },
  img_cnn: { rec: "Fine-tune a pretrained CNN/ViT, or train a CNN from scratch if images are unusual (medical, satellite, sensor)", why: "Convolutions share weights across positions, so they learn visual patterns efficiently.", try: ["Pretrained ResNet/EfficientNet baseline", "Mixed precision for speed", "Track validation loss for overfitting"], lessons: ["cnns", "mixed-precision", "debugging-training"] },
  img_detect: { rec: "An object detector such as YOLO (fine-tuned on your boxes)", why: "Detectors predict box coordinates and classes in one pass; YOLO models run in real time even on edge devices.", try: ["Label a few hundred images with boxes", "Fine-tune a small YOLO", "Export to ONNX for deployment"], lessons: ["vision-app", "deployment"] },
  img_gen: { rec: "Diffusion models (e.g. Stable Diffusion, optionally with LoRA fine-tuning)", why: "Diffusion is the current state of the art for image quality and controllability.", try: ["Use a pretrained model locally", "LoRA fine-tune on 10–50 images of your style"], avoid: "Training from scratch: needs millions of images.", lessons: ["diffusion", "lora-finetuning"] },
  txt_task: {
    q: "What is the text task?",
    options: [
      { label: "Classify (spam, sentiment, topic)", next: "txt_cls" },
      { label: "Answer questions about my documents", next: "txt_rag" },
      { label: "Chat / write / summarize", next: "txt_llm" },
      { label: "Find similar texts (search)", next: "txt_search" },
    ],
  },
  txt_cls: { rec: "Embeddings + logistic regression, or fine-tune a small transformer (e.g. DistilBERT)", why: "Sentence embeddings capture meaning; a linear classifier on top is fast and needs little data. Fine-tuning helps when you have thousands of labels.", try: ["TF-IDF + logistic regression baseline", "Embeddings + logistic regression", "Few-shot prompt a local LLM for comparison"], lessons: ["embeddings", "logistic-regression", "prompting"] },
  txt_rag: { rec: "Retrieval-augmented generation (RAG): embeddings + vector search + a local LLM", why: "The LLM answers from retrieved passages, so it can use your private, up-to-date documents and cite sources.", try: ["Chunk 200–500 tokens with overlap", "Hybrid keyword + embedding search", "Build a small eval set"], avoid: "Fine-tuning to teach facts: it is expensive and still hallucinates.", lessons: ["rag", "rag-evaluation"] },
  txt_llm: { rec: "A local LLM (via Ollama / llama.cpp) with careful prompting; fine-tune with LoRA only if prompting fails", why: "Modern small models (1–8B parameters) run on laptops and handle most writing tasks with good prompts.", try: ["Prompt with role + format + examples", "Quantized 4-bit model for speed", "LoRA fine-tune for a consistent style"], lessons: ["local-chatbot", "prompting", "lora-finetuning"] },
  txt_search: { rec: "Embedding model + vector index (cosine similarity)", why: "Embeddings put similar meanings near each other, so search works even without shared keywords.", try: ["nomic-embed-text or similar", "Store vectors in LanceDB/Chroma", "Combine with keyword search (hybrid)"], lessons: ["embeddings", "rag"] },
  ts_task: {
    q: "What do you need from the time series?",
    options: [
      { label: "Forecast future values", next: "ts_fc" },
      { label: "Detect faults / anomalies", next: "ts_anom" },
      { label: "Recognize events on a tiny device", next: "ts_tiny" },
    ],
  },
  ts_fc: { rec: "Seasonal naive baseline → gradient boosting on lag features → (only then) LSTM/transformer", why: "Simple baselines are surprisingly hard to beat. Boosting with lag and calendar features is strong and fast.", try: ["Seasonal naive", "Lag features + LightGBM", "Always validate on the future, never shuffled"], lessons: ["time-series", "gradient-boosting", "rnns"] },
  ts_anom: { rec: "Rolling statistics (z-score) first; autoencoders for complex multi-sensor patterns", why: "Learn normal behaviour from healthy periods; flag deviations. Thresholds trade early detection against false alarms.", try: ["Rolling z-score with hysteresis", "Spectral features for vibration", "Autoencoder reconstruction error"], lessons: ["anomaly-detection", "sensor-anomaly", "autoencoders"] },
  ts_tiny: { rec: "TinyML: hand-crafted features + a small dense network, quantized to int8", why: "Microcontrollers have kilobytes of RAM. Features shrink the input and int8 shrinks the model 4×.", try: ["Window the signal (e.g. 1 s)", "Features: std, peak-to-peak, zero crossings", "TensorFlow Lite Micro / Edge Impulse"], lessons: ["tinyml-workflow", "quantization-pruning"] },
  rl: { rec: "Bandits for one-off choices; Q-learning for small discrete worlds; PPO for complex or continuous control", why: "RL learns from trial and error with rewards, not labels. Start with the simplest formulation that captures the problem.", try: ["Simulate the environment first", "Shape rewards carefully", "Compare against a hand-written policy"], avoid: "RL when you have labelled examples: supervised learning is far more sample-efficient.", lessons: ["reinforcement-learning"] },
  graph: { rec: "Graph neural networks (GCN, GraphSAGE), or graph features + gradient boosting", why: "GNNs pass messages along edges so each node learns from its neighbourhood.", try: ["Degree/PageRank features + boosting baseline", "2–3 layer GCN", "Watch for over-smoothing"], lessons: ["gnns"] },
};

export const MODEL_COLUMNS = ["Model", "Best for", "Data needed", "Compute", "Explainable?", "Watch out for"];
export const MODEL_ROWS: string[][] = [
  ["Linear / ridge regression", "Numbers with roughly linear effects", "Small", "Tiny", "Yes", "Curves, outliers"],
  ["Logistic regression", "Yes/no or category, baselines", "Small", "Tiny", "Yes", "Non-linear boundaries unless you add features"],
  ["k-nearest neighbours", "Small data, irregular boundaries", "Small–medium", "Slow at prediction", "Somewhat", "Unscaled features, many dimensions"],
  ["Naive Bayes", "Text classification baselines", "Small", "Tiny", "Yes", "Correlated features"],
  ["Decision tree", "Rules people can read", "Small–medium", "Small", "Yes", "Overfitting when deep"],
  ["Random forest", "Robust tabular baseline", "Medium", "Medium", "Partly", "Large models, extrapolation"],
  ["Gradient boosting", "Best accuracy on tables", "Medium–large", "Medium", "With SHAP", "Overfitting without early stopping"],
  ["SVM", "Medium data, clear margins", "Small–medium", "Grows fast with rows", "Linear: yes", "Scaling, kernel choice"],
  ["k-means / DBSCAN", "Finding groups without labels", "Any", "Small", "Yes", "Choosing k, feature scale"],
  ["PCA / UMAP", "Compress or visualize", "Any", "Small", "PCA: yes", "UMAP distances aren't meaningful"],
  ["Isolation forest", "Anomalies in many columns", "Medium", "Small", "Partly", "Contamination setting"],
  ["MLP (dense net)", "Learned features, mixed inputs", "Large", "Medium", "No", "Tuning, overfitting"],
  ["CNN", "Images, spectrograms", "Large (or pretrained)", "High (GPU)", "Saliency maps", "Needs augmentation"],
  ["RNN / LSTM", "Short sequences, streaming", "Large", "Medium", "No", "Long-range memory, slow training"],
  ["Transformer", "Text, long sequences, almost anything at scale", "Very large (or pretrained)", "Very high", "Attention ≠ explanation", "Cost, context length"],
  ["Autoencoder / VAE", "Compression, anomalies, generation", "Large", "Medium", "No", "Blurry outputs"],
  ["GAN", "Sharp image generation", "Large", "High", "No", "Unstable training, mode collapse"],
  ["Diffusion", "High-quality images/audio", "Very large (or pretrained)", "Very high", "No", "Slow sampling, memorization"],
  ["GNN", "Graphs: molecules, social, networks", "Medium–large", "Medium", "No", "Over-smoothing"],
  ["Q-learning / PPO", "Sequential decisions with rewards", "Simulator / many trials", "High", "No", "Reward hacking, instability"],
  ["RAG + LLM", "Questions over your documents", "Your documents", "Medium (local LLM)", "Cites sources", "Retrieval misses, hallucination"],
  ["TinyML net", "On-device sensing", "Medium", "Microcontroller", "No", "RAM/flash limits, feature parity"],
];
