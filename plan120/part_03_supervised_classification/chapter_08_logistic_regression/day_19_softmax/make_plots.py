"""Make the Day 19 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_19_softmax/make_plots.py

Only training rows are drawn. The test rows are not used.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, cross_val_predict

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
INK = "#222222"

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train = order[:1257]
X_train, y_train = X[train], y[train]


def final_model():
    return LogisticRegression(C=0.1, max_iter=10000)


def out_of_fold():
    cv = KFold(5, shuffle=True, random_state=42)
    probs = cross_val_predict(final_model(), X_train, y_train, cv=cv, method="predict_proba")
    return probs.argmax(axis=1)


def confusion_digits(pred):
    cm = confusion_matrix(y_train, pred)
    errors = np.ma.masked_array(cm, mask=np.eye(10, dtype=bool))
    colours = LinearSegmentedColormap.from_list("blues", ["#ffffff", BLUE, "#0d3b73"])
    colours.set_bad("#e6e5e1")                      # the diagonal is grey: correct answers
    fig, ax = plt.subplots(figsize=(8, 6.8))
    image = ax.imshow(errors, cmap=colours, vmin=0, vmax=errors.max())
    for i in range(10):
        for j in range(10):
            if cm[i, j] == 0:
                continue
            ink = "white" if i != j and cm[i, j] >= 3 else INK
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=ink,
                    fontsize=10 if i != j else 9, fontweight="bold" if i != j else "normal")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticks(np.arange(-0.5, 10), minor=True)
    ax.set_yticks(np.arange(-0.5, 10), minor=True)
    ax.grid(which="minor", color="#d9d8d4", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    wrong = int((pred != y_train).sum())
    ax.set_title(f"Digits, 1,257 training pictures, out-of-fold: {wrong} errors\n"
                 "(grey diagonal = correct; blue = errors)", loc="left")
    fig.colorbar(image, ax=ax, label="Number of errors", shrink=0.85)
    fig.tight_layout()
    fig.savefig(PLOTS / "confusion_digits.png", dpi=115)
    plt.close(fig)


def mistakes_1_8(pred):
    wrong = [i for i in range(len(y_train)) if pred[i] != y_train[i] and {int(y_train[i]), int(pred[i])} == {1, 8}]
    wrong.sort(key=lambda i: (-y_train[i], i))      # the 8 -> 1 pictures first
    fig, axes = plt.subplots(2, 5, figsize=(10, 5.2))
    panels = [(X_train[i], f"true {y_train[i]}, read as {pred[i]}") for i in wrong]
    panels += [(X_train[y_train == 1].mean(axis=0), "average training 1"),
               (X_train[y_train == 8].mean(axis=0), "average training 8")]
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (pixels, title) in zip(axes.ravel(), panels):
        ax.imshow(pixels.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"All {len(wrong)} out-of-fold errors between 1 and 8, and the two average pictures")
    fig.tight_layout()
    fig.savefig(PLOTS / "mistakes_1_8.png", dpi=115)
    plt.close(fig)


def weights():
    model = final_model().fit(X_train, y_train)
    limit = np.abs(model.coef_).max()
    colours = LinearSegmentedColormap.from_list("red_grey_blue", ["#b8322f", "#f0efec", BLUE])
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.9))
    for digit, ax in enumerate(axes.ravel()):
        image = ax.imshow(model.coef_[digit].reshape(8, 8), cmap=colours, vmin=-limit, vmax=limit)
        ax.set_title(f"weights for digit {digit}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Final model: blue pixels raise the score of the digit, red pixels lower it")
    fig.tight_layout(rect=(0, 0, 0.90, 1))
    bar = fig.add_axes((0.915, 0.12, 0.015, 0.68))
    fig.colorbar(image, cax=bar, label="Weight")
    fig.savefig(PLOTS / "weights.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    predictions = out_of_fold()
    confusion_digits(predictions)
    mistakes_1_8(predictions)
    weights()
    print("Saved 3 pictures in", PLOTS)
