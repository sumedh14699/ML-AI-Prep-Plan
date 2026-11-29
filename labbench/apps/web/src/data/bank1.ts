import { bug, mcq, num, order, tf, type Bank } from "./bankTypes";

export const B1: Bank = {
  "what-is-ml": [
    mcq("Grouping customers by behaviour with no labels is…", ["Clustering (unsupervised)", "Regression on a numeric target", "Supervised classification", "Reinforcement learning"], 0, "No labels means unsupervised learning."),
    mcq("Predicting whether a transaction is fraud (yes/no) is…", ["Classification", "Regression", "Clustering", "Dimensionality reduction"], 0, "The output is a category."),
    tf("True or false?", [["ML is the best tool when you can write the rule in a few lines.", false, "Just write the rule."], ["Supervised learning needs labelled examples.", true], ["More data always fixes a wrong model type.", false]]),
    order("Order the learning loop.", ["Collect labelled examples", "Pick a model and loss", "Adjust parameters to reduce the loss", "Evaluate on unseen data"], "Data, model, optimize, evaluate."),
  ],
  "ml-pipeline": [
    num("1,000 rows split 70/15/15 into train/validation/test. How many rows are in the test set?", 150, "15% of 1,000."),
    bug("Which line leaks information from the test set?", ["X_tr, X_te = train_test_split(X)", "scaler = StandardScaler().fit(X)", "X_tr_s = scaler.transform(X_tr)", "model.fit(X_tr_s, y_tr)"], 1, "The scaler was fitted on all of X including the test rows. Fit on X_tr only."),
    mcq("A DummyClassifier baseline scores 0.90 and your model 0.91. What does that tell you?", ["The model adds almost nothing", "The model is clearly great", "The data must be clean", "The metric must be wrong"], 0, "Always compare against a baseline."),
    order("Order the ML project steps.", ["Define the problem and metric", "Collect and split data", "Build features and train a baseline", "Tune, evaluate once on the test set, deploy"], "The test set is touched once at the end."),
  ],
  "linear-regression": [
    num("Line y = 2x + 1. What does it predict for x = 4?", 9, "2×4 + 1 = 9."),
    num("Targets are 3, 5, 7. Predictions are 2, 5, 9. What is the mean squared error?", 1.667, "Errors 1, 0, −2 → squares 1, 0, 4 → mean 5/3.", { tol: 0.02 }),
    mcq("Gradient descent updates a weight by…", ["w ← w − lr × gradient", "w ← w + gradient", "w ← w × learning rate", "w ← gradient alone"], 0, "Step against the slope."),
    tf("True or false?", [["Squared error is more sensitive to outliers than absolute error.", true], ["The best-fit line always passes through every point.", false], ["A larger learning rate always converges faster.", false, "It can overshoot and diverge."]]),
  ],
  "logistic-regression": [
    num("What is the sigmoid of 0?", 0.5, "σ(0) = 1 / (1 + 1) = 0.5."),
    mcq("A logistic model gives P(spam) = 0.8. With a 0.5 threshold the prediction is…", ["Spam", "Not spam", "Undefined", "Needs more data"], 0, "0.8 ≥ 0.5."),
    mcq("The decision boundary of logistic regression on two features is…", ["A straight line", "A circle around one class", "A tree of axis-aligned boxes", "A random wiggly curve"], 0, "w·x + b = 0 is linear."),
    tf("True or false?", [["Cross-entropy punishes confident wrong answers heavily.", true], ["Logistic regression is used for predicting numbers.", false, "Despite the name it classifies."], ["Adding x² features lets it draw curved boundaries.", true]]),
  ],
  "cross-validation": [
    num("5-fold CV on 1,000 rows. How many rows are in each validation fold?", 200, "1000 / 5 = 200."),
    mcq("Rows from the same patient appear in both train and validation folds. This is…", ["Leakage", "Regularization", "Normalization", "Stratification"], 0, "Use a group split."),
    bug("Which line causes target leakage in a time-series forecast?", ["df = df.sort_values('date')", "df['roll'] = df['sales'].rolling(7).mean()", "train, test = df[:-30], df[-30:]", "model.fit(train[['roll']], train['sales'])"], 1, "The rolling window includes today's sales, the value being predicted. Shift by one day first."),
    tf("True or false?", [["Stratified folds keep class proportions similar in every fold.", true], ["You may tune hyperparameters on the test set.", false], ["A large spread across folds can signal an unstable model or leakage.", true]]),
  ],
  metrics: [
    num("TP = 40, FP = 10, FN = 20. What is the precision?", 0.8, "40 / (40 + 10) = 0.8."),
    num("Same counts (TP = 40, FP = 10, FN = 20). What is the recall?", 0.667, "40 / (40 + 20) = 0.667.", { tol: 0.01 }),
    mcq("A dataset is 99% negative. A model that always predicts negative has accuracy…", ["99%", "50%", "1%", "0%"], 0, "That's why accuracy misleads on imbalanced data."),
    tf("True or false?", [["Raising the threshold usually increases precision and lowers recall.", true], ["ROC AUC 0.5 means a perfect model.", false], ["RMSE penalises large errors more than MAE.", true]]),
  ],
  "bias-variance": [
    mcq("Train error 25%, validation error 26%. The best fix is…", ["A more flexible model or better features", "More regularization", "More dropout", "Early stopping"], 0, "Both are high and close: underfitting (high bias)."),
    mcq("Increasing the L2 penalty makes a model…", ["Smoother and lower variance", "More flexible, with higher variance", "Faster to train and nothing else", "Perfectly accurate on training data"], 0, "Regularization shrinks weights."),
    tf("True or false?", [["Overfit models have low training error and high validation error.", true], ["More training data usually reduces variance.", true], ["A degree-15 polynomial on 10 points is likely underfit.", false, "It will overfit."]]),
    order("Order from simplest to most flexible model.", ["Constant (the mean)", "Straight line", "Degree-3 polynomial", "Degree-15 polynomial"], "Complexity grows with the degree."),
  ],
  "decision-trees": [
    num("A node has 30 positives and 70 negatives. What is its Gini impurity?", 0.42, "1 − 0.3² − 0.7² = 0.42.", { tol: 0.01 }),
    mcq("What does max_depth limit?", ["How many questions deep the tree can go", "The number of features it may use", "The learning rate of each split", "The number of classes it can output"], 0, "Shallower trees overfit less."),
    tf("True or false?", [["Tree splits are always axis-aligned in scikit-learn.", true], ["A fully grown tree usually has near-perfect training accuracy.", true], ["Trees need feature scaling.", false]]),
  ],
  "random-forests": [
    mcq("A bootstrap sample is drawn…", ["With replacement", "Without replacement", "Only from the test set", "From the mean"], 0, "Rows can repeat; about 63% appear."),
    num("About what percentage of rows are left out of each bootstrap sample (out-of-bag)?", 37, "Roughly 1/e ≈ 37%.", { tol: 3, unit: "%" }),
    tf("True or false?", [["Averaging many decorrelated trees reduces variance.", true], ["Random forests can extrapolate beyond the training range.", false], ["More trees always cause overfitting.", false]]),
  ],
  "gradient-boosting": [
    mcq("Which setting makes boosting more cautious per step?", ["A smaller learning rate", "A larger learning rate", "Fewer input features", "Dropping the validation set"], 0, "Shrinkage slows each correction."),
    tf("True or false?", [["Boosting trains trees in sequence on previous errors.", true], ["Early stopping prevents overfitting by choosing the number of trees.", true], ["Random forests and boosting train trees the same way.", false]]),
    order("Order one boosting round.", ["Compute residuals of the current ensemble", "Fit a small tree to the residuals", "Scale it by the learning rate", "Add it to the ensemble"], "Residuals, tree, shrink, add."),
  ],
  svm: [
    mcq("Support vectors are…", ["Points on or inside the margin", "All of the training points", "The class means", "Randomly chosen samples"], 0, "Other points have no influence."),
    mcq("A very large C in an SVM means…", ["Few margin violations allowed (narrow margin)", "A wide, tolerant margin", "No kernel at all", "No training needed"], 0, "Large C punishes violations heavily."),
    tf("True or false?", [["SVMs need scaled features.", true], ["The RBF kernel can learn curved boundaries.", true], ["SVM training cost stays flat as rows grow.", false]]),
  ],
  "knn-naive-bayes": [
    mcq("Which k is most likely to overfit?", ["k = 1", "k = 25", "k = 101", "k = N"], 0, "k = 1 memorizes noise."),
    num("A kNN with k = 5 finds 3 'spam' and 2 'ham' neighbours. P(spam) is…", 0.6, "3 / 5 = 0.6."),
    tf("True or false?", [["kNN needs a training step that learns weights.", false], ["Naive Bayes assumes features are independent given the class.", true], ["Laplace smoothing avoids zero probabilities for unseen words.", true]]),
  ],
  clustering: [
    mcq("k-means assigns each point to…", ["The nearest centroid", "The largest cluster", "A random cluster", "The farthest centroid"], 0, "Then centroids move to the mean."),
    order("Order one k-means iteration.", ["Assign each point to its nearest centroid", "Recompute each centroid as the mean of its points", "Check whether assignments changed", "Stop when nothing changes"], "Assign, update, check."),
    tf("True or false?", [["DBSCAN can mark points as noise.", true], ["k-means always finds the same result from any start.", false], ["Features should usually be scaled before k-means.", true]]),
  ],
  "pca-and-umap": [
    num("PC1 explains 60% and PC2 explains 25% of variance. How much do both keep together?", 85, "60 + 25 = 85%.", { unit: "%" }),
    mcq("PCA directions are chosen to maximise…", ["Variance along each component", "Separation between classes", "Sparsity of the weights", "Distance between clusters"], 0, "PCA is unsupervised."),
    tf("True or false?", [["PCA is sensitive to feature scale.", true], ["t-SNE preserves distances between far-apart clusters.", false], ["Principal components are orthogonal.", true]]),
  ],
  "anomaly-detection": [
    mcq("Why use hysteresis on an anomaly alert?", ["To stop flapping near the threshold", "To raise the alert threshold", "To label the data automatically", "To speed up inference"], 0, "Different on/off thresholds prevent flapping."),
    tf("True or false?", [["Contaminated 'normal' training data can hide anomalies.", true], ["Anomaly detection always needs many labelled anomalies.", false], ["Isolation forests isolate unusual points in fewer splits.", true]]),
    num("A feature has mean 50 and std 5. How many standard deviations from the mean is 65?", 3, "(65 − 50) / 5 = 3."),
  ],
  "time-series": [
    mcq("Which split is correct for forecasting?", ["Train on the past, test on the future", "A random shuffle of all rows", "Test on the oldest data", "Alphabetical order of dates"], 0, "Never let the model see the future."),
    tf("True or false?", [["A seasonal-naive forecast repeats the value from one season ago.", true], ["Lag features use past values as inputs.", true], ["Shuffling time series rows is fine for validation.", false]]),
    num("Daily data with a weekly cycle: seasonal period in steps is…", 7, "Seven days per cycle."),
  ],
  "feature-engineering": [
    num("One-hot encoding a 'city' column with 5 distinct values creates how many columns?", 5, "One column per value (or 4 if you drop one)."),
    mcq("Why add an 'is_missing' flag when imputing?", ["Missingness itself can be informative", "To reduce the number of columns", "To scale the data", "To avoid needing scaling"], 0, "The model can learn from the pattern of missing values."),
    tf("True or false?", [["Target encoding must be computed inside the CV folds.", true], ["Trees need standardised inputs.", false], ["A log transform helps with right-skewed values like prices.", true]]),
  ],
  "hyperparameter-tuning": [
    mcq("Search a learning rate on…", ["A log scale", "A linear scale from 0 to 1", "Integers only", "A fixed list of one value"], 0, "Its effect is multiplicative."),
    tf("True or false?", [["Random search often beats grid search for the same budget.", true], ["You can tune on the test set if you are careful.", false], ["Number of trees and depth are hyperparameters.", true]]),
    num("Grid search over 4 learning rates × 3 depths × 5-fold CV trains how many models?", 60, "4 × 3 × 5 = 60."),
  ],
  explainability: [
    mcq("Permutation importance measures…", ["Score drop when a column is shuffled", "The variance of the column", "Its correlation with the target", "Its share of missing values"], 0, "Larger drop means the model relies on it."),
    tf("True or false?", [["High importance proves a feature causes the outcome.", false], ["Correlated features can split importance between them.", true], ["SHAP values add up to the prediction minus the average prediction.", true]]),
    mcq("A regulator wants to understand each decision. Which model fits best?", ["Shallow tree or logistic regression", "A huge ensemble with no explanations", "A random guess for each case", "A deep GAN"], 0, "Interpretable models are easier to audit."),
  ],
  "decision-center": [
    mcq("Small tabular dataset (800 rows), explainability required. Start with…", ["Logistic regression or a shallow tree", "A large transformer", "A GAN", "k-means clustering"], 0, "Simple and explainable."),
    mcq("Images with a few hundred labels. Best start?", ["Fine-tune a pretrained CNN", "Train a big CNN from scratch", "Naive Bayes on pixels", "k-means"], 0, "Transfer learning needs little data."),
    tf("True or false?", [["Always build a baseline before a complex model.", true], ["Gradient boosting is usually strong on tabular data.", true], ["Model choice should ignore latency and memory.", false]]),
  ],
};
