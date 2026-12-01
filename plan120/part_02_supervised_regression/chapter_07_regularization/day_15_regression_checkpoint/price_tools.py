"""Shared code of the Day 15 Price predictor.

The lesson, the saved model and the API all import this ONE file, so training
and real use run the same steps.

Why a separate file? A saved model remembers functions by NAME (module + function).
A program that loads the model must be able to import that module. A function that
lives only in a notebook cell or in your training script cannot be found later.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

NUMBERS = ["carat", "depth", "table", "x", "y", "z"]
WORDS = ["cut", "color", "clarity"]
FEATURES = NUMBERS + WORDS


def load_diamonds(path="datasets/diamonds_sample.csv"):
    """Read the sample and drop exact duplicate rows (before any split)."""
    return pd.read_csv(path).drop_duplicates().reset_index(drop=True)


def split_rows(n, seed=42):
    """Return (train, validation, test) row numbers: 70 / 15 / 15 percent."""
    order = np.random.default_rng(seed).permutation(n)
    a, b = int(0.70 * n), int(0.85 * n)
    return order[:a], order[a:b], order[b:]


def clean_table(table):
    """Make every kind of 'not known' look the same (NaN).

    - Number columns must hold numbers: None becomes NaN, and text such as "big"
      raises an error instead of being guessed.
    - A size of 0 mm is impossible, so it means 'not known'.
    - SimpleImputer does not treat None as missing in text columns, so None -> NaN.
    """
    table = table.copy()
    table[NUMBERS] = table[NUMBERS].astype(float)
    for column in ["x", "y", "z"]:
        table[column] = table[column].where(table[column] > 0)
    words = table[WORDS].astype(object)
    table[WORDS] = words.where(words.notna(), np.nan)
    return table


def price_model(model, degree=1, log_price=True):
    """clean -> impute -> encode -> scale -> (powers -> scale) -> model."""
    numbers = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    words = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    steps = [("clean", FunctionTransformer(clean_table)),
             ("columns", ColumnTransformer([("numbers", numbers, NUMBERS), ("words", words, WORDS)]))]
    if degree > 1:
        steps += [("powers", PolynomialFeatures(degree, include_bias=False)),
                  ("rescale", StandardScaler())]
    pipeline = Pipeline(steps + [("model", model)])
    if log_price:
        # learn log(price); give predictions back in dollars
        return TransformedTargetRegressor(pipeline, func=np.log, inverse_func=np.exp)
    return pipeline
