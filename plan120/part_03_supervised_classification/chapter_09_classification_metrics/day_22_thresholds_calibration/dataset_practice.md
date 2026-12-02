# Day 22 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. All splits use seed 42 (the Day 1 split). Lessons 1 to 6 use only the training and validation rows.
Costs: C_FP = 20 (a wasted offer), C_FN = 200 (a lost customer), as in the lesson.

| Dataset | One row is... | Positive class (label 1) | From |
|---|---|---|---|
| `churn.csv` | one phone customer | the customer left | UCI Iranian Churn Dataset |

---

## Lesson 1 — A weak model with the right threshold (churn)
**Predict:** a logistic regression and a forest are compared at threshold 0.5 and at the formula threshold 0.0909. Which model is better at 0.5? What happens to the logistic regression at 0.0909: can it get close to the forest at 0.5?

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
truth = y[val]

models = {"logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)),
          "random forest": RandomForestClassifier(300, random_state=0)}
for name, model in models.items():
    scores = model.fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
    for t in [0.5, 20 / 220]:
        called = scores >= t
        fp, fn = int((called & (truth == 0)).sum()), int((~called & (truth == 1)).sum())
        print(f"{name:<20} threshold {t:.4f}: FP {fp:>3} | FN {fn:>3} | cost {20 * fp + 200 * fn}")
```

<details><summary>Check after you try</summary>

The forest is much better at 0.5 (3,140 against 10,380). But the logistic regression at **0.0909** costs **3,120**: as good as the forest at its default. The logistic regression is **careful** at 0.5 (9 false alarms and 51 misses), and the low threshold fixes most of that (96 false alarms and 6 misses). The forest at 0.0909 costs 1,280, the best of the four. A weak model with the right threshold can beat a better model with the wrong one.
</details>

---

## Lesson 2 — When a false alarm is the expensive mistake (churn)
**Predict:** now the offer is expensive (C_FP = 200) and a lost customer is cheap (C_FN = 20). What does the formula say? What does the best threshold look like on the forest scores?

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
scores = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
truth = y[val]

C_FP, C_FN = 200, 20
def cost(t):
    called = scores >= t
    return C_FP * int((called & (truth == 0)).sum()) + C_FN * int((~called & (truth == 1)).sum())

candidates = np.unique(np.r_[scores, np.inf])
costs = np.array([cost(t) for t in candidates])
best = candidates[np.flatnonzero(costs == costs.min())[-1]]
formula = C_FP / (C_FP + C_FN)
print(f"formula threshold {formula:.3f} | cost there: {cost(formula)}")
print(f"best threshold {best:.3f} | cost {costs.min()} | cost at 0.5: {cost(0.5)} | nobody: {cost(np.inf)}")
```

<details><summary>Check after you try</summary>

The formula says **0.909**: a false alarm is ten times as costly as a miss, so we offer only when we are very sure. The best threshold on the validation rows is **0.720**, with cost **920**. At 0.5 the cost is 1,700, which is **worse than doing nothing** (nobody: 1,540). The formula threshold 0.909 costs **1,280**: much better than 0.5, but not as good as the best (920). (The formula is a first guess. The forest's probabilities are not perfect at the high end, and the validation rows have only a few customers there.)
</details>

---

## Lesson 3 — Never calibrate on the rows the model trained on (churn)
**Predict:** is the forest's Brier score on its own **training** rows lower or higher than on the validation rows? By how much?

```python
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
forest = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train])

for name, rows in [("training rows", train), ("validation rows", val)]:
    p = forest.predict_proba(X.iloc[rows])[:, 1]
    real, predicted = calibration_curve(y[rows], p, n_bins=5, strategy="quantile")
    print(f"{name:<16} Brier {brier_score_loss(y[rows], p):.4f}")
    print("  predicted:", predicted.round(2), "| real:", real.round(2))
```

<details><summary>Check after you try</summary>

The Brier score on the training rows is **0.0069**, against **0.0396** on the validation rows: six times lower. The forest has seen these rows, so it looks almost perfect on them. A calibration map learned on training rows would believe the model is much better than it is. This is why `CalibratedClassifierCV` uses **out-of-fold** predictions.
</details>

---

## Lesson 4 — The ranking stays, the probabilities break
**Predict:** replace each forest score `p` by `p ** 3`. This never changes the order of the scores. What happens to the ROC-AUC and to the Brier score?

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
scores = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
truth = y[val]
for name, p in [("p", scores), ("p ** 3", scores ** 3)]:
    print(f"{name:<7} ROC-AUC {roc_auc_score(truth, p):.4f} | Brier {brier_score_loss(truth, p):.4f}")
```

<details><summary>Check after you try</summary>

The ROC-AUC does not change (**0.9806**): the order is the same. The Brier score goes from **0.0396** to **0.0656**, a lot worse: cubing pushes every probability toward 0, so "0.3" now means a much smaller number than the real share. Ranking and calibration are two different qualities.
</details>

---

## Lesson 5 — Does calibration make the formula threshold work? (churn)
**Predict:** the balanced logistic regression of lesson section 5 gives probabilities that are too high. What happens to the cost at the formula threshold 0.0909 after a sigmoid calibration?

```python
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
truth = y[val]

balanced = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000, class_weight="balanced"))
models = {"raw": balanced.fit(X.iloc[train], y[train]),
          "sigmoid": CalibratedClassifierCV(balanced, method="sigmoid", cv=5).fit(X.iloc[train], y[train])}
for name, model in models.items():
    scores = model.predict_proba(X.iloc[val])[:, 1]
    called = scores >= 20 / 220
    fp, fn = int((called & (truth == 0)).sum()), int((~called & (truth == 1)).sum())
    print(f"{name:<8} offers sent {called.sum():>3} | FP {fp:>3} | FN {fn} | cost {20 * fp + 200 * fn}")
```

<details><summary>Check after you try</summary>

Before calibration, the model sends **259** offers (182 false alarms, no misses) and the cost is **3,640**. After the sigmoid map it sends **168** offers (97 false alarms, 6 misses) and the cost is **3,140**. The probabilities were too high, so the formula threshold was too low in practice. After calibration the same formula threshold works better (3,140 against 3,640), about as well as the plain logistic regression of lesson 1 (3,120 at 0.0909).
</details>

---

## Lesson 6 — Sigmoid or isotonic with few rows? (churn)
**Predict:** use only the **first 300** training rows (instead of 2,205) to train the forest and to calibrate it. Does calibration lower the Brier score on the validation rows? Which method is better?

```python
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
small = train[:300]
print("churners among the 300 rows:", int(y[small].sum()))
raw = RandomForestClassifier(300, random_state=0).fit(X.iloc[small], y[small])
print(f"{'raw':<9} Brier {brier_score_loss(y[val], raw.predict_proba(X.iloc[val])[:, 1]):.4f}")
for method in ["sigmoid", "isotonic"]:
    model = CalibratedClassifierCV(RandomForestClassifier(300, random_state=0), method=method, cv=5).fit(X.iloc[small], y[small])
    print(f"{method:<9} Brier {brier_score_loss(y[val], model.predict_proba(X.iloc[val])[:, 1]):.4f}")
```

<details><summary>Check after you try</summary>

No. On 300 rows (50 churners): raw **0.0699**, sigmoid **0.0724**, isotonic **0.0716**. Both maps are slightly **worse** than no calibration. With so few rows, the map is noisy. Also, `CalibratedClassifierCV` with `cv=5` trains each of its 5 models on 240 rows, fewer than the 300 used by the raw model. The differences are small (0.002), so do not read a winner between sigmoid and isotonic. Calibration needs enough rows, and it is not always a gain.
</details>

---

## Lesson 7 — A bad request to the API
**Predict:** what does the API answer if `age` is the text `"thirty"`? Which part of the answer tells you the field?

```python
import json
import sys

sys.path.insert(0, "project")
from app import app
from churn_model import FEATURES, load_split
from fastapi.testclient import TestClient

client = TestClient(app)
_, validation, _ = load_split()
customer = json.loads(validation.iloc[0][FEATURES].to_json())
customer["age"] = "thirty"
reply = client.post("/predict", json=customer)
print(reply.status_code)
print(reply.json()["detail"][0]["loc"], "|", reply.json()["detail"][0]["msg"])
```

<details><summary>Check after you try</summary>

The API answers **422** (unprocessable input). The `loc` is `['body', 'age']`, so you see which field is wrong, and the message says: "Input should be a valid integer, unable to parse string as an integer". The model is never called with a bad value, because pydantic checks the input first.
</details>

---

## Final task — report to the retention manager
The manager asks: **"Which customers do we call, and how sure are you?"**

Write 5 sentences:
1. Say which threshold you use, and how you got it from the costs.
2. Say what the model finds on the test rows, with the numbers (misses and offers).
3. Say what you would tell the manager about the cost of one extra alarm.
4. Say what happens to the threshold if a retention offer becomes twice as expensive.
5. Say how you checked that "0.3" from the model means about 30%.

Put your answer in [results_log.md](results_log.md).
