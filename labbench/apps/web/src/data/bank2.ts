import { bug, mcq, num, order, tf, type Bank } from "./bankTypes";

export const B2: Bank = {
  perceptron: [
    num("Weights (2, −1), bias 0.5, inputs (1, 3). What is w·x + b?", -0.5, "2×1 − 1×3 + 0.5 = −0.5, so a step activation outputs 0."),
    mcq("Which gate can a single perceptron NOT compute?", ["XOR", "AND", "OR", "NAND"], 0, "XOR is not linearly separable."),
    order("Order the perceptron learning rule.", ["Compute the output for an example", "Compare it with the target", "Nudge weights by learning rate × error × input", "Repeat over the data"], "Predict, compare, update, repeat."),
  ],
  "mlp-and-activations": [
    mcq("ReLU(−3) equals…", ["0", "−3", "3", "0.05"], 0, "max(0, x)."),
    num("A network 4 → 8 → 3 (with biases). How many parameters?", 67, "Layer 1: 4×8+8 = 40; layer 2: 8×3+3 = 27; total 67."),
    tf("True or false?", [["Stacking linear layers without activations is still linear.", true], ["Sigmoid is the usual choice for deep hidden layers.", false, "It saturates; ReLU/GELU are preferred."], ["More hidden neurons let a net draw more complex boundaries.", true]]),
  ],
  backpropagation: [
    num("y = (3x)², x = 2. What is dy/dx via the chain rule?", 36, "dy/dx = 2·(3x)·3 = 18x = 36."),
    mcq("Why do we multiply local derivatives along a path?", ["That is the chain rule", "It is just faster that way", "It normalises the weights", "It removes the bias terms"], 0, "d(output)/d(input) is the product of local slopes."),
    order("Order one training step.", ["Forward pass", "Compute the loss", "Backward pass for gradients", "Update the weights"], "Forward, loss, backward, update."),
    bug("Which line is in the wrong place?", ["for x, y in data:", "    opt.step()", "    loss = loss_fn(model(x), y)", "    loss.backward()"], 1, "The optimizer step runs before this batch's loss and gradients exist. The order must be zero_grad, forward, loss, backward, step."),
  ],
  "loss-functions": [
    num("Binary cross-entropy for true label 1 and predicted p = 0.5 is (natural log)…", 0.693, "−ln(0.5) = 0.693.", { tol: 0.01 }),
    mcq("Which loss is least sensitive to outliers?", ["Absolute error (MAE)", "Squared error (MSE)", "Cubed error", "Fourth-power error"], 0, "Its gradient is bounded."),
    tf("True or false?", [["Focal loss down-weights easy examples.", true], ["Squared error is the standard loss for classification probabilities.", false], ["Quantile (pinball) loss supports asymmetric costs.", true]]),
  ],
  optimizers: [
    mcq("Momentum helps because it…", ["It smooths zig-zags with past gradients", "It removes the need for a learning rate", "It uses exact second derivatives", "It shuffles the data each step"], 0, "It builds speed along consistent directions."),
    tf("True or false?", [["Adam keeps running averages of gradients and squared gradients.", true], ["A learning rate that is too high can make the loss explode.", true], ["SGD's step size adapts to each parameter automatically.", false]]),
    num("w = 1.0, gradient = 0.4, learning rate 0.5. What is w after one SGD step?", 0.8, "1.0 − 0.5×0.4 = 0.8."),
    order("Order a typical learning-rate schedule.", ["Warmup: ramp up from near zero", "Hold or decay from the peak", "Cosine/linear decay", "Small final rate"], "Warm up, then decay."),
  ],
  "init-normalization": [
    mcq("Initialising all weights to zero makes neurons…", ["Identical, so they never differentiate", "Faster to train", "Sparse", "Bigger"], 0, "Symmetry is never broken."),
    tf("True or false?", [["He initialisation suits ReLU layers.", true], ["LayerNorm depends on other examples in the batch.", false], ["Residual connections help gradients flow in deep nets.", true]]),
    num("Each layer multiplies the signal by 0.9. After 20 layers, roughly what fraction remains?", 0.12, "0.9²⁰ ≈ 0.12.", { tol: 0.01 }),
  ],
  "regularization-dl": [
    mcq("At test time dropout is…", ["Off", "On at 50%", "Doubled", "Applied to inputs only"], 0, "Call model.eval()."),
    bug("Which line makes the evaluation wrong?", ["model.train()", "for x, y in train: update(model, x, y)", "preds = model(x_val)", "print(accuracy(preds, y_val))"], 2, "Evaluation must run after model.eval() and inside torch.no_grad(); dropout/batch-norm are still in training mode."),
    tf("True or false?", [["Weight decay penalises large weights.", true], ["Early stopping restores the best validation checkpoint.", true], ["Data augmentation increases overfitting.", false]]),
  ],
  cnns: [
    num("Input 28×28, kernel 5×5, stride 1, no padding. Output side length?", 24, "28 − 5 + 1 = 24."),
    num("A conv layer: 3 input channels, 3×3 kernel, 16 filters, with biases. Parameters?", 448, "3·3·3·16 + 16 = 448."),
    mcq("Max pooling 2×2 on a 24×24 map gives…", ["12×12", "24×24", "6×6", "48×48"], 0, "Halves each side."),
    tf("True or false?", [["Weight sharing means one kernel is reused across the whole image.", true], ["CNN filters must be hand-designed.", false], ["Early layers tend to detect edges.", true]]),
  ],
  rnns: [
    mcq("Gradients that shrink exponentially over time steps are called…", ["Vanishing gradients", "Exploding gradients", "Dead neurons", "Overfitting"], 0, "Long-range learning stalls."),
    tf("True or false?", [["LSTMs use gates to control what to remember.", true], ["Gradient clipping helps with exploding gradients.", true], ["RNNs process all time steps in parallel.", false, "They are sequential; transformers parallelise."]]),
    num("A recurrent weight of 0.5 multiplies the gradient each step. After 10 steps the factor is about…", 0.001, "0.5¹⁰ ≈ 0.00098.", { tol: 0.0003 }),
  ],
  embeddings: [
    mcq("Cosine similarity of 1 between two embeddings means…", ["Same direction", "Opposite direction", "Orthogonal", "Equal length"], 0, "Cosine compares direction only."),
    tf("True or false?", [["Embeddings from text can encode social biases.", true], ["One-hot vectors put similar words close together.", false], ["Embedding dimensions are directly human-readable in learned models.", false]]),
    num("Cosine similarity of (1, 0) and (0, 1) is…", 0, "Perpendicular vectors have zero cosine.", { tol: 0.01 }),
  ],
  attention: [
    num("Query·key scores are (2, 0). After softmax what is the first weight (to 2 decimals)?", 0.88, "e² / (e² + 1) = 7.39 / 8.39 ≈ 0.88.", { tol: 0.01 }),
    mcq("Why divide scores by √d?", ["To keep the softmax from becoming too peaked", "To save memory", "To mask the future", "To remove the bias"], 0, "Dot products grow with dimension."),
    tf("True or false?", [["Causal masking hides future tokens.", true], ["Attention cost grows linearly with sequence length.", false, "Quadratic."], ["Multi-head attention runs several attention patterns in parallel.", true]]),
    order("Order the attention computation.", ["Project tokens to Q, K and V", "Compute scores QKᵀ/√d", "Apply softmax per row", "Multiply the weights by V"], "Project, score, softmax, mix."),
  ],
  transformer: [
    mcq("What does a positional encoding add?", ["Information about token order", "The meaning of each token", "Class labels for the text", "Random noise for regularization"], 0, "Attention alone ignores order."),
    tf("True or false?", [["A GPT block has attention then an MLP, each with a residual.", true], ["The MLP is applied to each token independently.", true], ["Transformers cannot process tokens in parallel during training.", false]]),
    num("d_model 768, MLP width 4× with biases ignored: parameters in the two MLP matrices of one block?", 4718592, "2 × 768 × 3072 = 4,718,592.", { tol: 50000 }),
  ],
  "tokenization-sampling": [
    mcq("Lower temperature makes sampling…", ["More deterministic", "More random and varied", "Longer outputs", "Faster generation"], 0, "Logits are divided by T before softmax."),
    num("Probabilities 0.5, 0.3, 0.1, 0.1. With top-p = 0.8, how many tokens are kept?", 2, "0.5 + 0.3 = 0.8 reaches the threshold at 2 tokens."),
    tf("True or false?", [["BPE merges the most frequent adjacent pair repeatedly.", true], ["Models see individual letters, which makes letter counting easy.", false], ["Greedy decoding can loop and repeat.", true]]),
  ],
  autoencoders: [
    mcq("A VAE's KL term encourages latent codes to…", ["Match a standard normal prior", "Collapse to a single point", "Be one-hot vectors", "Equal the input exactly"], 0, "It makes the latent space smooth and samplable."),
    tf("True or false?", [["Autoencoders learn a compressed code through a bottleneck.", true], ["High reconstruction error can flag anomalies.", true], ["A bottleneck as wide as the input forces useful features.", false]]),
    order("Order the autoencoder pipeline.", ["Input", "Encoder", "Latent code", "Decoder → reconstruction"], "Squeeze then rebuild."),
  ],
  gans: [
    mcq("The discriminator is trained to…", ["Tell real from fake", "Generate realistic images", "Reduce noise in images", "Compress the data"], 0, "It is a binary classifier."),
    tf("True or false?", [["Mode collapse is when the generator covers only a few modes.", true], ["GAN training is always stable.", false], ["The generator sees real data directly.", false, "It learns only through the discriminator's gradients."]]),
    mcq("If the discriminator wins too easily, the generator's gradients…", ["Vanish", "Explode", "Become exact", "Reverse"], 0, "Saturated outputs give little signal."),
  ],
  diffusion: [
    mcq("A diffusion network typically predicts…", ["The added noise", "The class", "The next pixel", "A discriminator score"], 0, "A regression on ε."),
    tf("True or false?", [["The forward process gradually adds Gaussian noise.", true], ["Sampling needs just one network pass.", false], ["Classifier-free guidance trades diversity for prompt fidelity.", true]]),
    order("Order diffusion sampling.", ["Start from pure noise", "Predict the noise", "Remove a bit of it", "Repeat until the sample is clean"], "Denoise step by step."),
  ],
  gnns: [
    num("After 2 message-passing layers a node sees neighbours up to how many hops away?", 2, "Each layer extends reach by one hop."),
    tf("True or false?", [["Aggregation like mean/sum is permutation invariant.", true], ["Too many layers can over-smooth node features.", true], ["GNNs need a fixed node order.", false]]),
    mcq("Which data is naturally a graph?", ["A molecule's atoms and bonds", "A sorted list of numbers", "A single image pixel", "A single scalar value"], 0, "Entities with relationships."),
  ],
  "reinforcement-learning": [
    num("Rewards 1, 1, 1 with discount γ = 0.5. What is the discounted return 1 + 0.5 + 0.25?", 1.75, "1 + γ + γ² = 1.75."),
    mcq("ε-greedy exploration with ε = 0 means…", ["Always exploit the best-known action", "Always act at random", "Learning stops", "Rewards are doubled"], 0, "No exploration."),
    tf("True or false?", [["Q-learning learns the value of actions in states.", true], ["RL needs labelled correct actions for each state.", false], ["A badly designed reward can be 'hacked'.", true]]),
  ],
  "contrastive-learning": [
    mcq("In contrastive learning, a positive pair is…", ["Two augmented views of the same item", "Two random unrelated items", "A label and its prediction", "A train and a test example"], 0, "They should map close together."),
    tf("True or false?", [["Without negatives, embeddings can collapse to one point.", true], ["CLIP aligns images and captions in a shared space.", true], ["A high temperature sharpens focus on the hardest negatives.", false, "Low temperature does."]]),
    num("For a batch of 8 items with one positive each, random similarity gives an InfoNCE loss of about ln(8) ≈ ?", 2.08, "ln 8 = 2.079.", { tol: 0.05 }),
  ],
  "llm-training-stages": [
    order("Order the LLM training stages.", ["Pretraining on web text", "Supervised fine-tuning on demonstrations", "Preference data collection", "RLHF or DPO alignment"], "Pretrain, SFT, preferences, align."),
    mcq("DPO optimises…", ["Preferred vs rejected answers directly", "Next-token loss on web text", "Image quality scores", "Tokenizer merge rules"], 0, "No separate reward model needed."),
    tf("True or false?", [["Pretraining uses the most compute.", true], ["A reward model can learn spurious cues like length.", true], ["SFT teaches the assistant response format.", true], ["RLHF is used for the initial next-token pretraining.", false, "Pretraining is plain next-token prediction; RLHF comes last."]]),
  ],
  "inference-tricks": [
    num("An 8B model at 4 bits per weight needs about how many GB for weights?", 4, "8e9 × 0.5 byte = 4 GB (plus a little overhead).", { tol: 0.4 }),
    mcq("The KV cache stores…", ["Keys and values of past tokens", "The model's weights", "The tokenizer's vocabulary", "The gradients"], 0, "So decoding skips recomputation."),
    tf("True or false?", [["Decoding is usually memory-bandwidth bound.", true], ["Speculative decoding changes the output distribution.", false], ["Grouped-query attention shrinks the KV cache.", true]]),
  ],
  "scaling-laws": [
    mcq("Compute-optimal training balances…", ["Model size and training tokens", "Colour and speed of the run", "Batch size only", "The number of layers only"], 0, "Chinchilla: about 20 tokens per parameter."),
    num("A 7B model trained compute-optimally sees about how many billion tokens (20 per parameter)?", 140, "7 × 20 = 140 billion."),
    tf("True or false?", [["Loss often follows a power law in compute.", true], ["Scaling laws guarantee every skill improves smoothly.", false], ["Small models trained longer can be cheaper to serve.", true]]),
  ],
  interpretability: [
    mcq("A probe predicts a concept from activations at 95%. This shows…", ["The info is present, not necessarily used", "The model definitely uses it", "The probe is overfitting", "The model is fair"], 0, "Presence is not use."),
    tf("True or false?", [["Saliency maps should be sanity-checked.", true], ["Attention weights are always faithful explanations.", false], ["Ablating a component tests whether it matters causally.", true]]),
    mcq("Superposition means…", ["Neurons encode several unrelated features", "Neurons are duplicated across layers", "The model is simply bigger", "Weights are shared between layers"], 0, "Features outnumber neurons."),
  ],
};
