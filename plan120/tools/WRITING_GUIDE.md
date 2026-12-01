# How to write one study day

This guide is for anyone (a person or an AI agent) who writes a new day of the study book.

## The reader
- A **beginner** in AI and ML. English is **not** their first language.
- They are learning Python.
- Goal: understand deeply, and pass **international job interviews**.

## The model to copy
`plan120/part_01_start_here/chapter_03_correlation/` is the finished example. Read **all** of its files first.
Match its tone, layout and depth. A new day is about the **same size**: aim for 500 to 650 lines in `lesson.md`,
and **never more than 700**, with code and output included. Run the checker with `--max-lines 700`.
Do not pad. A longer lesson is not a better lesson. If a day has many topics, keep every topic but:
show less code in the lesson (move extra experiments to `dataset_practice.md`), print shorter outputs,
and say each thing once.

Every numbered concept section ends with **both** a Quick check and an Interview answer.

## What to cover
The course map in `notes/ai_ml_book/` is the list of topics. For your day, cover **every bullet**:
Idea, Equation, Build, Measure, Improve, Interview, Done when, and "New math today".
Read the days before and after yours. Teach your own topics fully. Do not teach the neighbours' topics:
give one sentence and say which day teaches it.

If the map asks for something you cannot do here, say so in your report. Do not drop it silently.

## Easy English
- Short sentences. Common words. One idea per sentence.
- Explain every new word the first time, with a tiny example.
- Explain every symbol in every equation. Teach new maths here, at the moment it is needed.
- Use small tables and small text diagrams.

## For each concept in the lesson
1. A short story or everyday example.
2. A written **definition** in plain words.
3. The **steps**: for each step, what it means, when it happens, who does it, and how.
4. **By hand** with tiny numbers, if there is an equation. Show every line of the calculation.
5. **When** this choice is best, **why**, and when it is a bad choice.
6. A **Quick check** question. Put its answer in `answers.md`.
7. An **Interview answer**: two to four simple sentences the reader can say aloud.

The lesson also has:
- the algorithm **from scratch** first, then with the **library**, and a check that both agree;
- **measure** (the metric, compared with a baseline) and **error analysis** (which rows are wrong, and why);
- an **improve ladder** (V1, V2, ...) with real scores from real runs;
- a **libraries** table: what it does, why, when to use it, and what to be careful about;
- a final summary table and "Done when".

## Data
- Dataset examples use **real public datasets**. Name the source in the day's `README.md`.
- Good sources: scikit-learn built-in and `fetch_*` datasets, OpenML, the seaborn example data,
  well-known public datasets on Hugging Face.
- Save small tables (under 2 MB) as CSV files in the day's `datasets/` folder, so the code runs offline.
  For large data, load it through the library cache, and do not copy it into the book.
- Tiny numbers you invent are allowed **only** for hand calculations, and for simulations that teach an idea
  (for example, noise around a curve). Say clearly that they are made for practice.
- **Do not use HR, payroll or HRM data or examples**, even if the course map names them.
  Use a public dataset and mention the change in your report.
- **One exception: the final capstone project (Days 128 to 132) is the HRM project.**
  This includes Days 109 and 110 in the rule above: they use another topic, although the course map names HR.
  For the capstone, never use real people's personal or payroll data.
- Do not invent facts about a dataset. Check column names, units and row counts by running code.
- **The book is in a public repository.** Copy a data file into the book only if its licence clearly allows
  sharing (for example public domain, CC0 or CC BY), or if the same file is already in the book. If the licence
  is unknown, load the data with a library at run time instead, or choose another dataset.
  Write the licence you found in the day's `README.md`.
- **Split first, explore second.** Even while you only explore, do not print summaries, plots or rows that
  include the test rows.
- If `api.openml.org` shows a certificate error, use the main host `openml.org`. Never turn off certificate checks.
- Never pick features, settings or models by looking at **test** rows. Show no leakage in any example.

## Numbers and code must be true
- Never type an output by hand. Run the code and copy what it printed.
- Every number in the text (scores, counts, differences) must come from a run you did.
- Every claim in words must agree with the numbers. If an "improvement" does not improve, **say so** and explain.
  That is a good lesson. Never tune the story to look better.
- Avoid "always" and "never" for rules that are only usual. State the conditions.
- Set random seeds. Do not show timings or other changing values in an `output` block. The same is true for
  numbers that depend on tiny rounding noise, such as the result of inverting an almost singular matrix:
  they can differ on another computer.

## Code block rules (the checker uses them)
- Every ```` ```python ```` block runs **on its own**, with the day folder as the current folder.
  Repeat the imports and the data loading in each block.
- In `lesson.md`, a block that prints something is followed at once by an ```` ```output ```` block
  with exactly that output.
- Code that cannot run on this computer (paid API, missing library, server not running) is marked
  ```` ```python norun ````. It has **no** output block. Say in the text that it was not run, and why.
- Never write `plt.show()` in a way that is needed for the output. The checker uses a non-window backend.

## Files in each day folder
| File | Contents |
|---|---|
| `README.md` | question of the day, reading order, test command, dataset sources |
| `lesson.md` | the lesson |
| `dataset_practice.md` | for each main topic: predict, run, then a hidden "Check after you try" |
| `practice.py` | 4 to 8 small functions or classes. Each body is only `raise NotImplementedError("TODO: write NAME")`, with a docstring and a hint |
| `test_practice.py` | pytest checks, compared with trusted libraries or hand-checked values |
| `answers.md` | answers to quick checks and the final task. No full practice code |
| `interview_notes.md` | 12 to 20 questions with simple answers, and a last-minute card |
| `results_log.md` | an empty table for the learner |
| `datasets/` | small CSV files, if the day needs them |
| `make_plots.py` and `plots/` | pictures, if pictures help |

`test_practice.py` must load the practice file by path, with a **unique** module name for the day:

```text
spec = importlib.util.spec_from_file_location("day4_practice", Path(__file__).with_name("practice.py"))
```

Every test must **fail** on the unfinished `practice.py` and **pass** with correct solutions.
Tests must not need the internet.

## Pictures
Make pictures with Matplotlib in `make_plots.py`. Use one blue (`#2a78d6`) for one series.
With several series, add a legend and use different marker shapes or line styles as well as colour.
One y-axis per chart. Give every chart a title and axis names. **Open each saved picture and look at it**:
check that text does not overlap and that the picture shows what the lesson says.

## Check your work
Write a complete solved copy of `practice.py` **outside the book** (use the scratchpad folder).
Then run, from the project folder:

```text
venv\Scripts\python.exe plan120/tools/check_day.py DAY_FOLDER --reference PATH_TO_SOLUTIONS.py
```

The day is finished only when it prints **PASS**. Fix the lesson, not the checker.

## Rules
- Write only inside your own day folder, plus your scratchpad files.
- Do not install or upgrade packages. If one is missing, use `norun` and report it.
- No paid API calls. Do not use or look for API keys or secrets.
- Download only public datasets or small public models from the well-known sources above.
  Never use `trust_remote_code`. Never run code that you downloaded. Keep any download under 500 MB.
- Do not run git commands that change anything. No commit, no push.
- Do not delete or change other days.
