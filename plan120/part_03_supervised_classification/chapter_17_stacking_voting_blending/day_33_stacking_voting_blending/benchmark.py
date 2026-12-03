"""The tabular benchmark of Days 4 to 33 with the times (the lesson shows the scores and one run of the times).

Run from this day folder:
    ..\\..\\..\\..\\venv\\Scripts\\python.exe benchmark.py

The scores are the same at every run. The times change from run to run and from computer to computer,
so compare the ORDER and the rough size, not the digits.
"""

from ens_tools import benchmark_models, score_model, spam_split


def main():
    X, y, _, _, _ = spam_split()
    print(f"{len(y)} training rows, {X.shape[1]} columns, 5-fold CV. Times are the mean over the 5 folds.")
    print(f"{'model':42s} {'Day':6s} {'CV accuracy':>12s}   {'fit one fold (s)':>16s}   {'predict one fold (s)':>20s}")
    for name, day, model in benchmark_models():
        r = score_model(model, X, y)
        print(f"{name:42s} {day:6s} {r['test_accuracy'].mean():12.4f}   {r['fit_time'].mean():16.2f}   {r['score_time'].mean():20.3f}")


if __name__ == "__main__":
    main()
