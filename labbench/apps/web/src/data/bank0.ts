import { bug, mcq, num, order, tf, type Bank } from "./bankTypes";

export const B0: Bank = {
  "python-basics": [
    mcq("Which line creates a dictionary?", ['x = [1, 2]', 'x = {"a": 1}', 'x = (1, 2)', 'x = "a:1"'], 1, "Curly braces with key: value pairs make a dict. Square brackets make a list, parentheses a tuple."),
    num("readings = [3, 8, 5, 10]. What does sum(readings) / len(readings) give?", 6.5, "26 / 4 = 6.5."),
    bug("This should print the squares of 1 to 4, but prints nothing useful. Which line is wrong?", ["squares = []", "for i in range(1, 4):", "    squares.append(i * i)", "print(squares)"], 1, "range(1, 4) stops before 4, so it gives 1, 2, 3. Use range(1, 5)."),
    order("Put the steps of a typical Python data script in order.", ["Import libraries", "Load the data", "Clean and transform it", "Compute or plot a result"], "Libraries first, then data, then cleaning, then results."),
  ],
  "numpy-broadcasting": [
    mcq("a has shape (4, 1) and b has shape (1, 5). What is the shape of a + b?", ["(4, 5)", "(5, 4)", "(4, 1)", "Error"], 0, "Size-1 dimensions are stretched: (4,1) and (1,5) broadcast to (4,5)."),
    num("x has shape (10, 3, 2). How many elements does it contain?", 60, "10 × 3 × 2 = 60."),
    bug("The goal is to subtract each row's mean from the row. Which line is wrong?", ["import numpy as np", "x = np.random.rand(5, 3)", "row_means = x.mean(axis=0)", "centered = x - row_means"], 2, "axis=0 averages down the columns. Row means need axis=1, with keepdims=True so the shape is (5,1) and broadcasts correctly."),
    tf("True or false?", [["Broadcasting copies the smaller array in memory before adding.", false, "It stretches virtually, without copying."], ["Shapes (3,) and (3,1) can be added and give (3,3).", true, "(3,) is treated as (1,3); the result is (3,3), a common silent bug."], ["Shapes (2,3) and (2,) can always be added.", false, "Trailing dimensions are compared: 3 vs 2 fails."]]),
  ],
  "pandas-plotting": [
    mcq("Which pandas call counts missing values per column?", ["df.isna().sum()", "df.count_missing()", "df.describe(missing=True)", "df.nulls()"], 0, "isna() gives a boolean table; sum() counts True per column."),
    num("A column has 200 rows and 15 are missing. What percentage is missing?", 7.5, "15 / 200 = 7.5%.", { unit: "%" }),
    order("Order a safe cleaning workflow.", ["Look at the raw data and its types", "Check missing values and outliers", "Decide how to fix each problem and write it down", "Re-check the cleaned data with a plot"], "Inspect before changing, and verify afterwards."),
    tf("True or false?", [["Dropping all rows with any missing value is always safe.", false, "It can discard lots of data and bias the sample."], ["A histogram shows how one variable is distributed.", true], ["A scatter plot of area against price needs both columns numeric.", true]]),
  ],
  "linear-algebra": [
    num("What is the dot product of (2, 3) and (4, −1)?", 5, "2×4 + 3×(−1) = 8 − 3 = 5."),
    mcq("A 2×2 matrix has determinant 0. What does it do to the plane?", ["Squashes it onto a line or point", "Rotates it without changing area", "Doubles every length", "Leaves the plane unchanged"], 0, "Zero determinant means area collapses, so information is lost and there is no inverse."),
    num("Multiplying a (5×3) matrix by a (3×2) matrix gives how many output elements?", 10, "The result has shape (5×2) = 10 elements."),
    tf("True or false?", [["Matrix multiplication is commutative (AB = BA).", false, "Order matters."], ["The identity matrix leaves every vector unchanged.", true], ["Cosine similarity depends on vector length.", false, "It only depends on direction."]]),
  ],
  probability: [
    num("A fair die is rolled once. What is P(roll > 4)?", 0.333, "Two outcomes (5, 6) of six: 1/3.", { tol: 0.01 }),
    mcq("Two independent events each have probability 0.5. P(both) is…", ["0.25", "0.5", "1.0", "0.75"], 0, "Independent: multiply, 0.5 × 0.5 = 0.25."),
    num("P(rain) = 0.2. What is P(no rain on each of 2 independent days)?", 0.64, "0.8 × 0.8 = 0.64.", { tol: 0.01 }),
    tf("True or false?", [["A probability can be greater than 1.", false], ["The standard normal distribution has mean 0.", true], ["Rolling a 6 makes another 6 less likely next time.", false, "Independent rolls have no memory (the gambler's fallacy)."]]),
  ],
  statistics: [
    num("Values: 2, 4, 6, 8, 100. What is the median?", 6, "Sorted middle value. The mean (24) is dragged up by 100."),
    mcq("Standard deviation is measured in…", ["The same units as the data", "Squared units of the data", "Percent of the mean", "It has no units"], 0, "Variance has squared units; its square root brings it back."),
    num("Mean of 10, 20, 30, 40 is…", 25, "100 / 4 = 25."),
    tf("True or false?", [["A correlation of −0.9 means a weak relationship.", false, "Strong, and negative."], ["Correlation proves causation.", false], ["Adding one huge outlier changes the mean more than the median.", true]]),
  ],
  derivatives: [
    num("What is the derivative of f(x) = 3x² at x = 2?", 12, "f′(x) = 6x, so 6 × 2 = 12."),
    mcq("At the bottom of a smooth bowl-shaped loss, the gradient is…", ["Zero", "Maximum", "Negative", "Infinite"], 0, "The slope is flat at a minimum."),
    num("d/dx of sin(2x) at x = 0 is…", 2, "Chain rule: 2·cos(2x), which is 2 at x = 0."),
    order("Order gradient descent's loop.", ["Compute the loss", "Compute the gradient", "Step against the gradient", "Repeat until the loss stops improving"], "Loss, gradient, update, repeat."),
  ],
  "dev-toolkit": [
    mcq("Which command creates a virtual environment named .venv?", ["python -m venv .venv", "pip create .venv", "git venv .venv", "python --env .venv"], 0, "The venv module builds the isolated environment."),
    order("Order a reproducible setup.", ["Create and activate the environment", "Install packages", "Freeze versions to requirements.txt", "Commit the code, not the .venv"], "Environment, install, freeze, commit."),
    tf("True or false?", [["Notebooks guarantee the cells ran in order.", false, "Hidden state from out-of-order runs causes bugs."], ["pip freeze lists installed package versions.", true], ["You should commit your .venv folder.", false]]),
  ],
};
