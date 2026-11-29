import { mcq, num, order, tf, type Bank } from "./bankTypes";

export const B6: Bank = {
  "capstone-plant-monitor": [
    mcq("The pump gets 10 minutes of cooldown logic. Where must it run?", ["On the device", "Only in the dashboard", "In the LLM", "In the database"], 0, "It must work offline."),
    tf("True or false?", [["The assistant should read live data through tools.", true], ["The LLM should control the pump without confirmation.", false], ["Sequence numbers help the ingest service ignore duplicates.", true]]),
    order("Order the build.", ["Simulate the firmware", "Wire and calibrate real sensors", "Set up broker and ingest", "Add anomaly rules, then the assistant"], "Hardware logic first, AI last."),
  ],
  "capstone-doc-assistant": [
    mcq("Wrong answers despite good retrieval point to…", ["Generation: prompt or model", "The PDF parser only", "Nothing; it is luck", "The GPU"], 0, "Check faithfulness."),
    tf("True or false?", [["Keep page numbers in metadata for citations.", true], ["Retrieved text is data, not instructions.", true], ["Skip an eval set for a small assistant.", false]]),
    num("Reciprocal rank fusion with k = 60: a document ranked 1st by one list (rank 0) scores 1/(60+0+1) = ?", 0.0164, "1/61 ≈ 0.0164.", { tol: 0.001 }),
  ],
  "capstone-edge-vision": [
    mcq("Why split photos by capture session?", ["Near-duplicate shots must not straddle the split", "To save disk space", "To balance the classes", "To speed up training"], 0, "Avoids leakage."),
    num("A model needs 0.8 GFLOPs per image on a device doing 20 GFLOP/s effective. Estimated fps?", 25, "20 / 0.8 = 25."),
    tf("True or false?", [["Measure fps and accuracy on the deployed device.", true], ["Lab accuracy always equals field accuracy.", false], ["Quantise and re-check accuracy.", true]]),
  ],
  "capstone-predictive-maintenance": [
    mcq("The two headline numbers for a detector are…", ["Detection delay and false-alarm rate", "Epochs and loss", "Model size and file colour", "Accuracy only"], 0, "They map to cost."),
    tf("True or false?", [["Validate across machines and mountings.", true], ["One machine is enough to test generalisation.", false], ["Persistence cuts false alarms at the cost of a little delay.", true]]),
    num("Windows every 10 s; an alert needs 3 consecutive anomalous windows. Minimum delay in seconds?", 30, "3 × 10 s = 30 s (at best)."),
  ],
  "capstone-research": [
    mcq("A 0.5% gain from one seed needs…", ["More seeds and an ablation", "Nothing more; publish it", "A bigger claim", "A new title"], 0, "Check noise and cause."),
    tf("True or false?", [["Pre-register the main comparison.", true], ["Report only the variant that won after trying twenty.", false], ["A limitations section makes work more useful.", true]]),
    order("Order the research loop.", ["Question and hypothesis", "Baseline", "Experiments with several seeds", "Analysis and write-up"], "State before you run."),
  ],
};
