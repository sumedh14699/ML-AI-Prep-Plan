import { bug, mcq, num, order, tf, type Bank } from "./bankTypes";

export const B3: Bank = {
  augmentation: [
    mcq("Which augmentation is risky for recognising digits?", ["Vertical flip", "Small shifts", "Slight noise", "Brightness change"], 0, "A flipped 6 or 9 changes meaning."),
    tf("True or false?", [["Augmentations must keep the label true.", true], ["Confident learning can flag suspicious labels.", true], ["More data always means better data.", false]]),
    mcq("Detector fails on night photos. Best first step?", ["Add night images or augment them", "Add layers", "Lower the learning rate", "Delete night photos from the test set"], 0, "Cover the failing condition."),
  ],
  "transfer-learning": [
    mcq("With 200 images, you should usually…", ["Freeze the backbone and train a new head", "Train from scratch", "Skip validation to save data", "Use no augmentation"], 0, "Pretrained features need little data."),
    num("Backbone 11.7M params, 10% unfrozen, head 512×5+5. Trainable parameters (nearest thousand)?", 1173000, "1.17M + 2,565 ≈ 1.17M.", { tol: 5000 }),
    tf("True or false?", [["Use a smaller learning rate for pretrained layers than for the new head.", true], ["Catastrophic forgetting can erase useful features.", true], ["Transfer learning only works within identical datasets.", false]]),
  ],
  "lora-finetuning": [
    num("LoRA on a 4096×4096 matrix with rank 8: trainable parameters in A and B?", 65536, "2 × 4096 × 8 = 65,536 (vs 16.8M for the full matrix)."),
    mcq("What does QLoRA add to LoRA?", ["A 4-bit quantised frozen base model", "More transformer layers", "A bigger LoRA rank", "No gradients at all"], 0, "It cuts memory further."),
    tf("True or false?", [["LoRA freezes the original weights.", true], ["Fine-tuning is the best way to inject new facts.", false, "Use RAG for facts."], ["LoRA adapters are small files.", true]]),
  ],
  distillation: [
    mcq("Higher distillation temperature makes teacher probabilities…", ["Softer, revealing class similarities", "Sharper and more confident", "Identical to the labels", "All zero"], 0, "Dark knowledge shows up."),
    tf("True or false?", [["The student can learn from unlabelled data labelled by the teacher.", true], ["A student always beats its teacher.", false], ["Distillation inherits the teacher's mistakes.", true]]),
    order("Order distillation.", ["Teacher predicts soft targets", "Student predicts at the same temperature", "Compute KL + label loss", "Update the student"], "Teacher guides the student."),
  ],
  "quantization-pruning": [
    num("A 50M-parameter model goes from float32 to int8. New size in MB?", 50, "50M × 1 byte = 50 MB (from 200 MB)."),
    mcq("Per-channel scales help when…", ["Channels have very different ranges", "All channels have the same range", "You use float32 everywhere", "There is no model yet"], 0, "Each channel gets its own resolution."),
    tf("True or false?", [["Magnitude pruning zeroes the smallest weights.", true], ["Unstructured pruning always speeds up CPUs.", false], ["Fine-tuning after pruning can recover accuracy.", true]]),
  ],
  "mixed-precision": [
    mcq("bfloat16 vs float16: bf16 has…", ["Float32's range with fewer mantissa bits", "More precision than fp16", "Eight fewer exponent bits", "No sign bit"], 0, "Range matters for stability."),
    tf("True or false?", [["Loss scaling avoids fp16 gradient underflow.", true], ["Gradient accumulation simulates larger batches.", true], ["float16 can hold values up to 1e38.", false, "Max about 65,504."]]),
    num("Micro-batch 8, accumulation steps 4. Effective batch size?", 32, "8 × 4 = 32."),
  ],
  "debugging-training": [
    mcq("Binary loss stuck at 0.693 means…", ["Model predicts 50/50 for everything", "A perfect model", "A perfectly tuned learning rate", "Heavy overfitting"], 0, "−ln(0.5)."),
    bug("Which line is the likely bug (loss never drops)?", ["model = Net()", "opt = Adam(model.parameters(), 1e-3)", "loss = criterion(model(x), y)", "opt.step()"], 3, "backward() is never called, so gradients are never computed."),
    tf("True or false?", [["Overfitting one tiny batch is a good sanity check.", true], ["NaN loss can come from log(0) or a huge learning rate.", true], ["If train and val loss both rise, regularise more.", false]]),
  ],
  "experiment-tracking": [
    mcq("Which is essential to reproduce a run?", ["Code version, data version, config and seed", "The colour of your screen", "The model of your laptop only", "Your chat history"], 0, "Everything that changes numbers."),
    tf("True or false?", [["Compare differences against seed-to-seed spread.", true], ["One run per variant is enough for a claim.", false], ["Logging runs lets you compare later.", true]]),
    order("Order a tracked experiment.", ["Write config and seed", "Run training", "Log metrics and artifacts", "Compare with earlier runs"], "Config, run, log, compare."),
  ],
  ablations: [
    mcq("An ablation changes…", ["One component at a time", "Everything at once", "Only the test data", "The evaluation metric"], 0, "Single changes show cause."),
    tf("True or false?", [["Use several seeds when comparing variants.", true], ["Write your hypothesis after seeing results.", false], ["Report rejected hypotheses too.", true]]),
    num("Variant A scores 0.90, 0.91, 0.89 across 3 seeds. What is the mean?", 0.9, "0.90.", { tol: 0.005 }),
  ],
  "paper-to-code": [
    order("Order the three-pass reading.", ["Skim abstract, figures, conclusion", "Read method and results", "Re-derive key equations and details", "Implement a minimal version"], "Skim, method, details, code."),
    mcq("Your reimplementation scores lower than the paper. First check…", ["Missing details: preprocessing, schedule, protocol", "Declare the paper wrong", "Tune on the test set", "Switch to a different dataset"], 0, "Small details matter."),
    tf("True or false?", [["A failed reproduction can still be useful knowledge.", true], ["Implement full scale first.", false], ["Compare with a baseline from the same code.", true]]),
  ],
  "custom-components": [
    mcq("Initialising a gate bias negative starts a gated residual block…", ["Near identity", "Fully open", "Random", "Dead"], 0, "The gate starts mostly closed."),
    tf("True or false?", [["Priors from physics help most when data is scarce and the law is trusted.", true], ["A custom loss never needs validation.", false], ["Local attention cuts cost from n² to n·w.", true]]),
    num("Sliding-window attention with window 128 on 4096 tokens: score entries per token?", 128, "Each token attends to at most 128 positions."),
  ],
  "responsible-ai": [
    mcq("Why slice metrics by group?", ["Averages hide subgroup failures", "To increase overall accuracy", "To save compute", "To avoid needing labels"], 0, "Gaps can hide inside the mean."),
    tf("True or false?", [["Dropping the gender column guarantees no gender bias.", false, "Proxies remain."], ["All fairness definitions can hold at once when base rates differ.", false], ["Model cards document intended use and limits.", true]]),
    mcq("On-device inference helps privacy because…", ["Raw data never leaves the device", "The models are smaller", "It is cheaper to run", "It is anonymous by law"], 0, "Less data in transit."),
  ],
};
