# Day 1 — Your First Machine Learning Project, From Question to Decision

> A lesson note for a student. Read it slowly. At the end of each section, stop and answer the
> **Think and discuss** questions in your own words before you read on.

**Files for today:** this chapter · [dataset_practice.md](dataset_practice.md) (a real dataset for each topic) · [practice.py](practice.py) (you write the code) ·
[test_practice.py](test_practice.py) (checks your code) · [results_log.md](results_log.md) (your scores) ·
[answers.md](answers.md) (open only after you try).

---

## Opening: a story

It is Monday morning. A manager at a health clinic comes to your desk and says:

> "We have records of our diabetes patients. Some get much worse after one year, and some do not.
> Can your AI tell us who will get worse?"

Many beginners open Python at once and train a model. A good engineer does not. First they ask:
*What exactly should I predict? Which data will I have at that moment? How will I know if my answer is good?
What will the clinic do with it?*

Today you will follow this story from the first question to the first decision. The model today is the
simplest one in the world. That is on purpose. Today you learn the **road**. Later days only change the car.

**After this chapter you will be able to:**

1. explain what machine learning is, and when you do not need it;
2. turn a business wish into a clear ML question;
3. make a data map and find data that must not be used;
4. split data in an honest way;
5. build a baseline model and measure it with MAE, MSE and RMSE, by hand and in code;
6. say which library you use, why, and when;
7. study the errors and make a decision;
8. answer interview questions about all of this.

**Plan your time (about 3.5 hours):** sections 1–5 take 90 minutes, sections 6–9 take 60 minutes,
practice and interview take 60 minutes.

---

## 1. What is machine learning?

### Why this matters
One day a manager or an interviewer will ask you, "What is machine learning?" If your answer is full of hard
words, they may think you do not understand it. By the end of this section you can explain it to a friend who
has never written code.

### The definition

> **Machine learning is a branch of artificial intelligence in which a computer learns patterns from data, and
> uses those patterns to make predictions or decisions on new data, without a person writing every rule.**

Break the sentence into parts:

| Part of the sentence | Meaning |
|---|---|
| **a branch of artificial intelligence** | AI is the wide field of making machines do tasks that seem to need intelligence. ML is one part of it |
| **learns patterns from data** | It studies examples and finds what repeats |
| **predictions or decisions** | It gives an output, such as a price, or "spam" |
| **on new data** | It must work on cases it has **not** seen. This is called **generalization** |
| **without a person writing every rule** | A person still writes the program that learns, and chooses the data and the method. The person does not write the pattern by hand |

**The classic textbook definition** (Tom Mitchell, *Machine Learning*, 1997). Interviewers often know it:

> *"A computer program is said to learn from experience E with respect to some class of tasks T and performance
> measure P, if its performance at tasks in T, as measured by P, improves with experience E."*

In easy words: **it is learning if the program gets better at a task when it gets more experience.**

| Letter | Meaning | Spam filter | Our clinic |
|---|---|---|---|
| **T** (task) | The job | Mark an email as spam or not | Predict the progression score |
| **E** (experience) | What it learns from | Old emails already marked | Old patients with known scores |
| **P** (performance) | How we measure it | For example, precision and recall | RMSE on new patients |

"Improves with more experience" is what we expect, but it is not automatic. Bad or wrong data does not help.

### How to answer in an interview

**Short answer (about 10 seconds):**
> "Machine learning is a way for computers to learn patterns from data and make predictions on new data,
> instead of following rules that a person wrote for every case."

**Fuller answer (about 40 seconds):**
> "Machine learning is a branch of AI. In traditional programming, a developer writes the rules, and the program
> applies them to data. In supervised machine learning, we give the algorithm data together with known answers,
> and it learns a model. We then use the model to predict new cases. The goal is to generalize, so we test it on
> data it did not see in training. For example, a spam filter learns from emails already marked as spam."

Learn the **ideas**, then say them in your own words. A memorized speech breaks at the first follow-up question.

### First, think about how you learned
How did you learn to know a ripe mango? Maybe nobody gave you a rule like "if the colour is yellow and it is a
little soft, it is ripe." You saw, touched and tasted **many mangoes**. Some were sweet and some were sour.
Slowly, your mind found the pattern. Now you can pick a good mango that you have **never seen before**.

Machine learning uses the same idea. We show the computer many examples, and it finds a pattern. Then it uses
the pattern on a new case. (The computer does not taste or understand anything. It only works with numbers.)

### Traditional programming: you write the rule
**Traditional programming** (some people say "the normal way") means that a developer **writes the exact
instructions**. The computer follows them and does not learn a pattern from examples. The payroll formulas and
billing rules in ordinary software work like this. **You** know the rule, and you tell the computer.

```text
rules  +  data      →  answers
```

Think of a bus ticket. The company says: *"A child under 18 pays half price."* The full price is 100.

| Data (age) | Your rule | Answer (price) |
|---|---|---|
| 12 | under 18, so half | 50 |
| 30 | not under 18, so full | 100 |

```py
if age < 18:
    price = 50
else:
    price = 100
```

There is nothing to learn here. The rule is already known, and it gives the right price every time.

### The machine learning way: the rule is found from examples
Now think about a different question: *"What price will this used motorbike sell for?"*

Nobody can write the exact rule. The price depends on the age, the distance driven, the brand, the condition
and more, all together. But you may have records of **old sales**:

| Age (years) | Distance (km) | Sold price (example numbers) |
|---|---|---|
| 1 | 8,000 | 120,000 |
| 3 | 25,000 | 90,000 |
| 6 | 60,000 | 55,000 |

You give the computer the details **and the real prices**. It looks for the connection between them.

```text
STEP 1, learn:    data  +  old answers  →  model
STEP 2, use:      new data  +  model    →  predicted answer
```

In step 1, the computer learns. In step 2, a new motorbike arrives. We do not know its price yet. The model
gives a **guess** based on what it learned.

Three rows only show the idea. A real model needs many more examples.

### Five words you must know

| Word | Simple meaning | In the motorbike story |
|---|---|---|
| **Data** | The facts we have | Age and distance of each motorbike |
| **Answer** (also called **target** or label) | The thing we want to know | The price |
| **Training** | Learning the pattern from old examples | Studying the old sales |
| **Model** | The pattern that was learned | The learned way to turn details into a price |
| **Prediction** | Using the model on a new case | Guessing the price of a new motorbike |

Remember: a prediction is a **guess**. It can be wrong. A big part of your job is to measure **how wrong**
it can be. You learn this in section 7.

### How does the machine learn inside? Six steps

We use a very small example. A worker is paid by the hour, but suppose we do **not** know the hourly rate.

| Hours worked (input `x`) | Pay (answer `y`) |
|---|---|
| 1 | 2 |
| 2 | 4 |
| 3 | 6 |

You can see the rule at once. The example is small so that you can see **how the computer finds it**.

**Step 1. Collect data.** Inputs and their known answers: the table above.

**Step 2. Choose the shape of the model.** *A person* chooses this. We choose:

```text
ŷ = w × x
```

`x` is the input, `ŷ` is the prediction, and `w` is a number that we do not know yet.
A number that the machine learns is called a **parameter** (here, a **weight**).

**Step 3. Make a guess.** Start with `w = 1`. The predictions are 1, 2, 3.

**Step 4. Measure the mistake.** The true answers are 2, 4, 6. The errors (true − predicted) are 1, 2, 3.
We turn them into **one number** called the **loss**. Here we use the average of the squared errors (MSE):

```text
loss = (1² + 2² + 3²) / 3 = 14 / 3 = 4.67
```

A smaller loss means the predictions are closer to the training answers.

**Step 5. Change the parameter to make the loss smaller.** Try other values:

| `w` | Predictions | Errors | Loss |
|---|---|---|---|
| 1 | 1, 2, 3 | 1, 2, 3 | 4.67 |
| 1.5 | 1.5, 3, 4.5 | 0.5, 1, 1.5 | 1.17 |
| **2** | 2, 4, 6 | 0, 0, 0 | **0** |
| 3 | 3, 6, 9 | −1, −2, −3 | 4.67 |

`w = 2` has the smallest loss. The machine has **learned** `w = 2`. A real algorithm does not try values by
hand. It uses a method such as **gradient descent** (Day 6) to decide how to change `w`.

**Step 6. Use the model on new data, and check it.** A worker works 5 hours:

```text
ŷ = 2 × 5 = 10
```

In a real project, we also test on rows with known answers that were **not** used in training. Real data has
noise, so the loss is usually **not** zero.

```text
data → choose model shape → guess → measure loss → improve parameters → (repeat) → test on new data → predict
                              ↑___________________________________|
```

| Interview word | In this example |
|---|---|
| **Algorithm** | The method that searches for a good `w` |
| **Model** | `ŷ = 2 × x`, the result of learning |
| **Parameter** | `w`, learned from data |
| **Loss function** | The rule that scores the mistakes (MSE) |
| **Training** | Steps 3 to 5, repeated |
| **Inference** (prediction) | Step 6, using the model |
| **Generalization** | Working well on data not used in training |

> **Important:** not every algorithm learns in exactly this way. A decision tree learns by choosing questions
> that split the data (Day 27). K-nearest neighbours mostly stores the data and compares new cases with it
> (Day 23). All of them still **use data to produce outputs for new cases**.

**Interview question: "What happens inside when a model trains?"**
*Simple answer:* "For many models, training starts with initial parameters. The model makes predictions, a loss
function measures the error, and an optimization method changes the parameters to reduce the loss. This repeats
until it stops improving enough. Then we check the model on unseen data. Some algorithms, such as decision
trees, learn in a different way."

### The workflow, explained slowly

#### A. What does "choose the model shape" mean?

The **model shape** is the **form of the formula**, with some numbers left **empty**.

- **You** choose the form.
- **The computer** finds the empty numbers (the **parameters**).

Think of a tailor. First the tailor decides **what to make**: a shirt or trousers. That is the **shape**.
Then the tailor takes **measurements** to make it fit. Those are the **parameters**.
Better measurements can never turn a shirt into trousers.

| Shape you choose | What it can describe | Parameters the computer finds |
|---|---|---|
| `ŷ = w × x` | A straight line that starts at zero | `w` |
| `ŷ = w × x + b` | A straight line with a starting amount | `w`, `b` |
| `ŷ = w1×x1 + w2×x2 + b` | The same idea with two inputs | `w1`, `w2`, `b` |
| `ŷ = w1×x + w2×x² + b` | A curve | `w1`, `w2`, `b` |
| Decision tree (yes/no questions) | Steps and groups | which questions to ask, and the answer at each end |
| Neural network (many layers) | Very complex patterns, such as images and text | many weights, sometimes billions |

In interviews, people also say **model family**, **model form** or **hypothesis class**. In deep learning,
the design of the network is called the **architecture**.

**Why the shape matters.** Now the company also gives a fixed 1 for travel:

| Hours `x` | 1 | 2 | 3 |
|---|---|---|---|
| Pay `y` | 3 | 5 | 7 |

| Shape | Best parameters | Loss |
|---|---|---|
| `ŷ = w × x` | `w = 2.43` | 0.14 (cannot reach 0) |
| `ŷ = w × x + b` | `w = 2`, `b = 1` | **0** |

The first shape has no place to keep the fixed 1. Even the **best** `w` still makes mistakes.

> **Remember:** changing parameters cannot fully repair a wrong shape.

#### B. When do we choose the shape?

**Before training starts.** And we may change it **after we check the results**.

1. **Know the question.** Is the answer a number or a category? (a number → regression; a category → classification)
2. **Look at the data.** Draw a plot. Do the points follow a line, a curve or groups? How many rows and inputs are there?
3. **Start with a simple shape.** It is fast and easy to explain.
4. **Train it**, which means finding its parameters.
5. **Check it on validation data** (rows not used in training).
6. **If it is not good enough**, try another shape and repeat steps 4 and 5.
7. **Choose the winner**, then check it **once** on the test data.

You usually do not know the best shape at the start. You **compare** shapes.

#### C. How are the parameters improved?

We go back to the first pay table (pay 2, 4, 6), with the shape `ŷ = w × x`. We start at `w = 1`.

The computer must answer two questions: **Which direction** should `w` move? **How far**?

It uses the **slope** of the loss (also called the **gradient**). The slope tells how the loss changes when
`w` increases a little.

| Slope | Meaning | What to do |
|---|---|---|
| Negative | Increasing `w` a little makes the loss go down | Increase `w` |
| Positive | Increasing `w` a little makes the loss go up | Decrease `w` |
| Zero | A flat point (for this loss, it is the bottom) | Stop |

Think of walking down a hill in fog. You cannot see the bottom. You feel which way the ground goes down,
take a step, and feel again.

**The update rule:**

```text
new w = old w − (learning rate × slope)
```

The **learning rate** controls the step size. A person chooses it.

**The slope for our loss:**

```text
slope = average of  2 × (ŷ − y) × x
```

You do not need to prove this formula today (Day 6). Today, learn to use it.
Note that here we write `ŷ − y` (predicted − true).

**One step by hand** (`w = 1`, learning rate `0.1`):

| `x` | `y` | `ŷ = 1 × x` | `ŷ − y` | `2 × (ŷ − y) × x` |
|---|---|---|---|---|
| 1 | 2 | 1 | −1 | −2 |
| 2 | 4 | 2 | −2 | −8 |
| 3 | 6 | 3 | −3 | −18 |

```text
slope = (−2 − 8 − 18) / 3 = −9.33
new w = 1 − (0.1 × −9.33) = 1.93
```

**Repeat:**

| Step | `w` before | Loss before | Slope | `w` after |
|---|---|---|---|---|
| 1 | 1.0000 | 4.6667 | −9.3333 | 1.9333 |
| 2 | 1.9333 | 0.0207 | −0.6222 | 1.9956 |
| 3 | 1.9956 | 0.0001 | −0.0415 | 1.9997 |

`w` gets closer and closer to **2**. Near the bottom the slope is small, so the steps become small.

**If the step is too big** (learning rate `0.3`):

| Step | `w` before | Loss before | `w` after |
|---|---|---|---|
| 1 | 1.00 | 4.67 | 3.80 |
| 2 | 3.80 | 15.12 | −1.24 |
| 3 | −1.24 | 48.99 | 7.83 |

`w` jumps over 2, lands farther away each time, and the loss **grows**. This is called **divergence**.
A learning rate that is much too small has a different problem: training is very slow.

**When does training stop?** For example: the loss almost stops falling, the validation score stops
improving, or a chosen maximum number of steps is reached.

> **Not all models use this method.** Simple linear regression can be solved directly with a formula.
> A decision tree chooses the best split, one at a time.

#### D. "Improve" has two meanings

Interviewers like this difference.

| | Improve the **parameters** | Improve the **model** |
|---|---|---|
| Who does it? | The computer | You (sometimes with a search tool) |
| When? | **During** training | **Between** training runs |
| What changes? | `w`, `b` | Data, input columns (features), model shape, settings |
| Judged with | Training loss | Validation score |

Settings such as the **learning rate** or the maximum depth of a tree are called **hyperparameters**.
A **parameter** is learned from data during training. A **hyperparameter** is set from outside the training,
by you or by a search tool.

**What should you try when the model is weak?**

| What you see | What it often means | What to try |
|---|---|---|
| Training error high, validation error high | **Underfitting**: the model has not captured the pattern | Better features, a more flexible shape; check that training finished |
| Training error low, validation error much higher | **Overfitting**: the model follows details that do not repeat | More data, a simpler shape, regularization (a penalty for complexity) |
| Both errors low enough for the goal | Good so far | Check once on the test data |

These are first clues, not proof. Also check for data mistakes and for differences between the two data sets.

#### E. The full workflow

```text
question → data → split into train / validation / test
                      ↓
             choose a model shape  ←──────────────────────┐
                      ↓                                   │
   TRAIN (computer):  guess → loss → update parameters    │  improve the model
                      ↑_______________|                   │  (you)
                      ↓                                   │
             check on validation → not good enough ───────┘
                      ↓ good enough
             test once → predict on new data
```

**Interview question: "How does a model improve during training?"**
*Simple answer:* "In gradient-based training, we calculate the gradient of the loss with respect to each
parameter. Then we move each parameter a small step in the opposite direction. The learning rate controls
the step size. We repeat until a stopping rule is met."

**Interview question: "What is the difference between a parameter and a hyperparameter?"**
*Simple answer:* "A parameter is learned from the training data, such as a weight. A hyperparameter controls
the model or the training and is set from outside, such as the learning rate. We compare hyperparameter
values on validation data, not on test data."

#### Try it yourself (on paper)

Use the first pay table (pay 2, 4, 6). Start at `w = 3`, with learning rate `0.1`.

1. Before you calculate: will the slope be positive or negative? Why?
2. Calculate the slope.
3. Calculate the new `w`.
4. Did you move closer to 2?

### What kind of problem is it?
Ask two simple questions.

**Question 1: Do the old examples have answers?**
If yes, it is **supervised learning**. It is like a student who studies questions together with their answers.
(If there are no answers and the computer only looks for groups or strange cases, it is **unsupervised
learning**. You meet it on Day 34.)

**Question 2: What kind of answer do we want?**

| The answer is | Name | Examples |
|---|---|---|
| An **amount** (a number) | **Regression** | price, sales, temperature |
| A **group** (a type) | **Classification** | spam or not spam; pass or fail |

A small trap: if groups are written as numbers, such as 1 = Sales and 2 = HR, it is still
**classification**. These numbers are only names.

**Our clinic story:** each old patient has a known score, so it is **supervised**. The score measures how the
disease progressed, and it is an amount, so it is **regression**.

### When you do not need machine learning
A good engineer does not use ML everywhere. First ask: *"Is there an easier way?"*

| Situation | Example | Better choice |
|---|---|---|
| A clear rule already works | VAT is a fixed percent | Write the rule |
| There are no old answers, and you cannot get them | A brand new service with no history | Collect data first; use a simple rule now |
| A wrong answer is dangerous and nobody checks it | A machine alone chooses a patient's medicine | Do not let a model decide alone |
| Nobody will act on the answer | A report that nobody uses | Do not build it |

People often forget the last one. Even a very good prediction is useless if it changes nothing.

### A story to remember
A shop owner says, "Use AI to calculate the discount." You ask, "How do you decide the discount today?"
The owner answers, "10% when the bill is more than 5,000." This is a clear rule. You need **one `if` line**,
not a model.

Later the owner says, "I want to know which customers may stop coming." Nobody knows the exact rule. If the
shop has old records that show who stopped, and the owner will do something with the answer, **now** ML may help.

### Think and discuss — with simple answers
First answer in your own words. Then read the writer's answer.

**Question 1. Give one office task that needs a rule, and one that may need ML. Why are they different?**

*Answer:* Calculating overtime pay from a company policy needs a **rule**, because the policy already says
how to calculate it. Guessing next month's sales **may need ML**, because nobody knows an exact rule, but
old sales can show a pattern. The difference is simple: **do we already know the rule?**

**Question 2. "Calculate this month's salary from the salary rules." Is this an ML problem?**

*Answer:* **No.** The salary rules tell us exactly what to do. A program with rules is easier to check and
explain. A model only guesses, and nobody wants a guessed salary. (ML could help with a different job, such as
finding unusual payments for a person to check.)

**Question 3. Change the clinic question into a classification problem.**

*Answer:* The first question is "**What** will the score be?" The answer is an amount, so it is regression.
Change it to: "Will the score be **above the high-risk limit**: yes or no?" Now the answer is a group, so it is
classification. The limit must be chosen with a doctor. We must not invent it.

> **Key notes: the whole section in six lines**
> 1. Normal program: **you** write the rule.
> 2. Machine learning: the computer **finds the pattern** from examples.
> 3. The learned pattern is the **model**.
> 4. Amount → regression. Group → classification.
> 5. Old examples with answers → supervised learning.
> 6. If a simple rule works, use the rule.

**Say it to a friend:** *"Machine learning means a computer learns a pattern from examples, and uses that
pattern to make a guess about something new."*

---

## 2. Discovery work: find the real question

### Why this matters
A model can be very accurate and still be useless, because it answers the wrong question.
The work of finding the right question is called **discovery**.

### The discussion
The manager gave you a **wish**: "tell us who will get worse". You must turn it into a **specification**:
a question so clear that two engineers would build the same thing. Here are the questions to ask,
and the kind of answers you want.

| Ask this | Why you ask | Clinic answer (our story) |
|---|---|---|
| What action will you take with the answer? | No action means no value | Patients at high risk get an earlier follow-up visit |
| Who uses it, and when? | Tells you what data exists at that time | A doctor, on the day of the first check |
| What exactly is "worse"? | Words like this are not measurable | A disease progression score, measured one year later |
| What do you do today? | This is the thing you must beat | Every patient gets the same follow-up plan |
| Which mistake costs more? | Chooses the metric and the limits | Missing a high-risk patient is worse than one extra visit |
| What old data do you have? | No data, no model | 442 patients with 10 measurements and the score |
| What must we not do? | Law, privacy, fairness | No names; a doctor always makes the final choice |

> The clinic answers are **made up for this lesson**. The data is real and public, but the manager is not.

Now we can write the specification in one paragraph:

> *On the day of a patient's first check, use only the measurements taken that day to predict the disease
> progression score one year later. A doctor uses the number to help choose who gets an early follow-up.
> The model must be clearly better than "give every patient the same number". A doctor decides, not the model.*

Read it again. It says **when** we predict, **what** we may use, **what** we predict, **who** uses it,
**what we must beat**, and **who decides**.

### The discovery order
```text
Wish → Action → Moment of prediction → Target → Data → Cost of mistakes → Success rule → Risks
```

Notice that "choose an algorithm" is not in this list. It comes much later.

### Think and discuss
1. The manager says, "I want 100% accuracy." What do you answer?
2. Which part of the specification would change if the doctor needed the answer one week **before** the first check?
3. **Your turn.** Take one wish from HR or sales (for example "find wrong payslips"). Write the seven answers
   and the one-paragraph specification.

> **Key notes**
> - Start from the action, not from the model.
> - Always find the *moment of prediction*.
> - Always ask what people do today. That is your first opponent.

---

## 3. Data mapping: know every column

### Why this matters
Most serious ML failures come from data, not from algorithms. A **data map** is a list that says, for every
column: where it comes from, what it means, and whether you are allowed to use it.

### The discussion
For each column, ask five questions:

1. **Source:** which system, form or machine creates it?
2. **Meaning:** what does one value mean? What is the unit?
3. **Type:** a number, a category, a date or text?
4. **Time:** do I know this value **at the moment of prediction**?
5. **Role:** is it a **feature** (input), the **target** (answer), or should I **drop** it?

Question 4 is the most important one. A column that you learn only *after* the moment of prediction will make
your model look great in testing and fail in real life. This is one kind of **data leakage**.

### The data map of our data
Our data is the diabetes set that comes with scikit-learn. Each row is one patient. The ten inputs were
measured at the start. The target is a score of disease progression one year later.

| Column | Meaning | Type | Known on first check? | Role |
|---|---|---|---|---|
| `age` | Age in years | number | yes | feature |
| `sex` | Sex, stored as 1 or 2 | **category** written as a number | yes | feature (check the code book) |
| `bmi` | Body mass index | number | yes | feature |
| `bp` | Average blood pressure | number | yes | feature |
| `s1` | Total serum cholesterol (TC) | number | yes, if lab results are ready | feature |
| `s2` | LDL cholesterol | number | same | feature |
| `s3` | HDL cholesterol | number | same | feature |
| `s4` | Total cholesterol / HDL | number | same | feature |
| `s5` | A log-scale blood fat (triglyceride) measure | number | same | feature |
| `s6` | Blood sugar level | number | same | feature |
| `target` | Progression score one year later | number | **no** | target |

Look at two traps:

- `sex` looks like a number, but 2 is not "twice" 1. It is a label. Also, the data does not tell us which code
  means which group. In a real project you must **ask**, not guess.
- The lab columns are "known on first check" **only if** the lab result arrives that day. If it arrives three
  days later, your specification and your model must change. You find this by talking to people, not by reading
  the file.

### A map with a leakage trap
Imagine the clinic sends you one more column: `followup_visits_next_year`. It will probably help the score
a lot, because sicker patients visit more. But on the first check, those visits have not happened yet.
**Drop it.** The data map catches this before any code is written.

### Mapping from system to model
In a company the data is spread over many tables. The map then also shows how it joins:

```text
patients (patient_id, birth_date, sex)
    └─ checks (patient_id, check_date, bmi, bp)
        └─ lab_results (patient_id, sample_date, result_date, s1..s6)   ← keep rows with result_date ≤ check_date
outcomes (patient_id, measure_date, score)                              ← target, about one year after check_date
```

You know SQL well. The new skill here is the **time rule** in each join: *only use what was known then.*

### Think and discuss
1. Add the column `medicine_started_after_check`. Feature, target or drop? Why?
2. `patient_id` is a number. Should it be a feature?
3. **Your turn.** Make a data map for payslips: at least six columns, with a "known at prediction time?" column.

> **Key notes**
> - Every column needs: source, meaning, type, time, role.
> - "Is it known at prediction time?" protects you from leakage.
> - A number is not always a quantity. It may be a label.

---

## 4. Understand the data before you model it

### Why this matters
You cannot judge an error of "75" if you do not know how big the target values are.

### The discussion
Load the data and ask simple questions: How many rows and columns? Are values missing? Are rows repeated?
How is the target spread?

```python
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False)   # real units, as a pandas table
df = data.frame

print(df.shape)
print("missing:", df.isna().sum().sum())
print("duplicate rows:", df.duplicated().sum())
print(df["target"].describe().round(2))
```

Output:

```text
(442, 11)
missing: 0
duplicate rows: 0
count    442.00
mean     152.13
std       77.09
min       25.00
25%       87.00
50%      140.50
75%      211.50
max      346.00
Name: target, dtype: float64
```

`scaled=False` matters. By default, scikit-learn gives you inputs that are already centered and scaled, using
**all** the rows. Real units are easier to understand, and you should learn to scale yourself, on training data
only (Day 11).

### Read the numbers like a story

| What we see | What it means | What we do |
|---|---|---|
| 442 rows | This is a **small** data set | Be careful: scores will change a lot from split to split |
| 0 missing, 0 duplicates | Clean today | Still check every time. Real data is rarely this clean |
| Target from 25 to 346 | An error of 75 is large | Always compare the error with this spread |
| Mean 152.13 is above the median 140.5 | Some high values pull the mean up | Look at a histogram; watch the high cases |
| Standard deviation 77.09 | Values are usually far from the mean | A mean prediction will miss by about this much |

### See it
A picture shows what numbers hide:

```py
import matplotlib.pyplot as plt

df["target"].hist(bins=30)
plt.axvline(df["target"].mean(), color="red", label="mean")
plt.axvline(df["target"].median(), color="black", label="median")
plt.xlabel("progression score")
plt.ylabel("patients")
plt.legend()
plt.show()
```

Run it. Describe the shape in two sentences in your notes.

### Think and discuss
1. If 30% of `bmi` were missing, what would you ask before you fill it?
2. Why is "no missing values" not the same as "good data"? (Think about a blood pressure of 0.)

> **Key notes**
> - Look first: shape, types, missing, duplicates, target spread, one picture.
> - Every finding should lead to a decision.

---

## 5. Splitting the data: an honest exam

### Why this matters
If a student sees the exam questions before the exam, the mark means nothing. A model is the same.
We must test it on data it did not learn from.

### The discussion
We cut the rows into three parts:

| Part | Share | Like in school | What you may do with it |
|---|---|---|---|
| **Train** | 70% | The textbook | Learn from it. Compute means, scales and weights here |
| **Validation** | 15% | A practice exam | Compare models and settings. You may look many times |
| **Test** | 15% | The final exam | Use it **once**, at the very end |

**Today you will not score the test part.** We lock it away.

### How the split works
```text
1. Make a list of row positions: 0, 1, 2, ... n-1
2. Shuffle the list with a fixed seed
3. First 70% → train, next 15% → validation, the rest → test
4. Check: no position is in two parts, and no position is lost
```

A **seed** is a start number for the random generator. The same seed gives the same shuffle, so you and your
team get the same result again.

```python
import numpy as np

rng = np.random.default_rng(42)
order = rng.permutation(len(df))          # shuffled row positions
train_i, val_i, test_i = np.split(order, [309, 375])

y = df["target"].to_numpy()
print(len(train_i), len(val_i), len(test_i))
print("train mean:", round(y[train_i].mean(), 2))
print("validation mean:", round(y[val_i].mean(), 2))
```

Output:

```text
309 66 67
train mean: 153.1
validation mean: 144.29
```

The numbers 309 and 375 are cut points for 442 rows. In [practice.py](practice.py) you will
write a function that finds these cut points for **any** number of rows.

The two means are not equal. With only 66 validation patients, this is normal. Chance matters.

### How much does chance matter?
We repeated the split with 200 different seeds. Each time we measured the same simple model on validation.
The error (RMSE, explained in section 7) moved from **65.6** to **87.1**, with an average of **77.5**.

Same data. Same model. Only the split changed. So on small data, never celebrate a small improvement from one
split. On Day 40 you will learn **cross-validation**, which uses many splits.

### When a random split is wrong

| Situation | Problem | Better split |
|---|---|---|
| Data over time (sales by month) | The model learns from the future | Train on the past, test on later months |
| Many rows for one person (12 payslips each) | The same person is in train and test | Keep all rows of a person in one part |
| Very rare class (1% fraud) | A part may get almost no fraud | Stratified split (keeps the same share) |

### Data leakage: the silent cheat
**Leakage** means that information from outside the training data gets into training. Here is a strong example.
We made **pure noise**: 100 rows, 5,000 random columns and a random target. There is nothing to learn.

- **Wrong way:** choose the 20 "best" columns using **all** rows, then split and train.
  Validation RMSE: **0.69**.
- **Right way:** split first, then choose the columns using only the training rows.
  Validation RMSE: **1.44**.
- **Baseline** (always predict the training mean): **1.03**.

The wrong way looks much better than the baseline, **but the data is only noise**. The right way shows the
truth: the model is worse than the baseline.

> **The rule:** split first. Everything that *learns* from data (a mean, a scale, a filled value, a chosen
> column) learns from the **training part only**.

### Think and discuss
1. You tried 50 models and chose the one with the best **test** score. What is wrong now?
2. You fill missing values with the mean of all rows before the split. Is it leakage? Is it big or small? Does the rule change?
3. How would you split your sales data? How would you split payslips?

> **Key notes**
> - Train to learn, validation to choose, test once.
> - Fix the seed and write it down.
> - Time data and group data need special splits.
> - Split first, learn second.

---

## 6. Your first algorithm: the baseline

### Why this matters
Is an error of 60 good? You cannot know until you know the error of doing almost nothing.
A **baseline** is a very simple method that every real model must beat.

### The discussion
You must predict the score of a new patient, and you may not look at any input. What number do you say?
A sensible choice is the **average** score of the training patients. You give every new patient the same number.

```text
TRAIN  (input: training targets)
    c ← sum of training targets / number of training rows
    save c

PREDICT  (input: m new rows)
    return a list with c repeated m times
```

| Question | Answer |
|---|---|
| What does it learn? | One number, `c` |
| Which inputs does it use? | None |
| Training cost | One pass over the training targets: O(n) |
| Prediction cost | One copy for each row: O(m) |
| Memory | One number |

It looks silly. It is very useful:

- It gives the **score to beat**.
- If a big model is not clearly better, your features may be weak, or your code may be wrong.
- If a model is *unbelievably* better, check for leakage.
- It is what the clinic does today in our story: the same plan for everyone.

### In scikit-learn
```python
from sklearn.dummy import DummyRegressor

X = df.drop(columns="target")

model = DummyRegressor(strategy="mean")
model.fit(X.iloc[train_i], y[train_i])        # learns one number
pred = model.predict(X.iloc[val_i])

print(round(float(pred[0]), 2), round(float(pred[-1]), 2))
```

Output:

```text
153.1 153.1
```

Every prediction is 153.1, the **training** mean. It is not 144.29, the validation mean.
The model never saw the validation answers.

### The pattern you will use for months
```text
model = SomeModel(settings)
model.fit(X_train, y_train)      # learn
pred = model.predict(X_val)      # use
score = metric(y_val, pred)      # measure
```

Almost every scikit-learn model follows these four lines.

### Think and discuss
1. What is a good baseline for forecasting tomorrow's sales? Is it the mean of all days?
2. For 99% normal payslips and 1% wrong ones, what is the baseline? Its accuracy is 99%. Why is that a problem?

> **Key notes**
> - Baseline first, always.
> - The baseline learns from training data too.
> - A different problem needs a different baseline.

---

## 7. The equations, from the lowest level

### Why this matters
In an interview, anyone can call a library. You must show what happens inside it.

### 7.1 The symbols

| Symbol | Say it | Meaning |
|---|---|---|
| `n` | "n" | The number of rows we measure |
| `i` | "i" | The row number, from 1 to n |
| `yᵢ` | "y i" | The true answer of row i |
| `ŷᵢ` | "y hat i" | The predicted answer of row i |
| `ȳ` | "y bar" | The average of the true answers |
| `Σ` | "sum" | Add all the values |
| `\|x\|` | "absolute x" | The size of x without its sign |

### 7.2 The error of one row
```text
eᵢ = yᵢ − ŷᵢ          (true − predicted)
```
- `eᵢ > 0`: the model predicted **too low**.
- `eᵢ < 0`: the model predicted **too high**.

With 66 rows we have 66 errors. We want **one** number that describes them all. If we just average the errors,
plus and minus values cancel. A model with errors +100 and −100 would get 0, which looks perfect.
So we must remove the sign. There are two common ways.

### 7.3 MAE: Mean Absolute Error
```text
MAE = (1/n) · Σ |yᵢ − ŷᵢ|
```
*Take the size of each error, then average.* The unit is the same as the target.
"On average we are wrong by this many points."

### 7.4 MSE: Mean Squared Error
```text
MSE = (1/n) · Σ (yᵢ − ŷᵢ)²
```
*Square each error, then average.* Big errors become much bigger: an error of 10 gives 100, and an error of
100 gives 10,000. The unit is **squared**, so it is hard to explain to a manager.

### 7.5 RMSE: Root Mean Squared Error
```text
RMSE = √MSE = √( (1/n) · Σ (yᵢ − ŷᵢ)² )
```
The square root brings the unit back to points. RMSE still gives more weight to big errors.
RMSE is never smaller than MAE. A large gap between them tells you that the error sizes are very different:
some rows have much bigger errors than others.

### 7.6 A full example by hand
Five patients have true scores `100, 150, 200, 250, 300`. Their mean is `1000 / 5 = 200`.
We predict 200 for all of them.

| i | yᵢ | ŷᵢ | eᵢ | \|eᵢ\| | eᵢ² |
|---|---|---|---|---|---|
| 1 | 100 | 200 | −100 | 100 | 10000 |
| 2 | 150 | 200 | −50 | 50 | 2500 |
| 3 | 200 | 200 | 0 | 0 | 0 |
| 4 | 250 | 200 | 50 | 50 | 2500 |
| 5 | 300 | 200 | 100 | 100 | 10000 |
| **sum** | | | **0** | **300** | **25000** |

```text
MAE  = 300 / 5    = 60
MSE  = 25000 / 5  = 5000
RMSE = √5000      = 70.71
```

Now try other numbers instead of 200:

| One number for everyone | MSE | RMSE |
|---|---|---|
| 150 | 7500 | 86.60 |
| 180 | 5400 | 73.48 |
| **200 (the mean)** | **5000** | **70.71** |
| 220 | 5400 | 73.48 |

The mean wins. Is this luck? No, and you can prove it.

### 7.7 Why the mean gives the smallest squared error
We want the number `c` that makes this as small as possible:

```text
L(c) = (1/n) · Σ (yᵢ − c)²
```

**Proof without calculus.** Write `yᵢ − c` as `(yᵢ − ȳ) + (ȳ − c)` and open the square:

```text
L(c) = (1/n) Σ (yᵢ − ȳ)²  +  2·(ȳ − c)·(1/n) Σ (yᵢ − ȳ)  +  (ȳ − c)²
```

The sum of the distances from the mean is always zero, so `Σ(yᵢ − ȳ) = 0` and the middle part disappears:

```text
L(c) = [spread of the data around its mean]  +  (ȳ − c)²
```

The first part does not depend on `c`. The second part is a square, so it can never be below zero.
It is zero only when `c = ȳ`. **So the best constant is the mean.** ∎

This formula also teaches something deep. If you choose a number that is 20 away from the mean, your MSE grows
by exactly 20² = 400. Look at the table: 5400 − 5000 = 400.

**The same proof with calculus** (you meet derivatives properly on Day 5). At the lowest point, the slope is zero:

```text
dL/dc = −(2/n) Σ (yᵢ − c) = 0   →   Σ yᵢ = n·c   →   c = ȳ
```

### 7.8 Why the median gives the smallest absolute error
Now we want the smallest `M(c) = (1/n) Σ |yᵢ − c|`.

Think of the values as houses on one road. You must build one shop at point `c`, and you want the smallest total
walking distance. Move the shop one step to the right. Each house on the **left** is now one step farther.
Each house on the **right** is one step nearer. So:

- more houses on the right → moving right makes the total **smaller**;
- more houses on the left → moving right makes the total **bigger**.

You stop where the number of houses on both sides is equal. That point is the **median**. ∎
(With an even number of values, every point between the two middle values is equally good.)

### 7.9 One strange patient changes the story
Change the last score from 300 to **800**. Now the mean is 300 and the median is 200.

| Prediction | MAE | RMSE |
|---|---|---|
| mean = 300 | 200 | **254.95** (better) |
| median = 200 | **160** (better) | 273.86 |

The two metrics **disagree** about which model is better. So the metric is not a small detail.
**You must choose it before you compare models**, and the cost of mistakes must guide you.

| Choose | When |
|---|---|
| **MAE** | You want "the typical miss", and one error of 100 costs about the same as ten errors of 10 |
| **RMSE** | One big miss is much worse than many small ones |
| **MSE** | Mostly inside training, because it is smooth and easy to work with |

### 7.10 The real baseline score
```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(y[val_i], pred)
mse = mean_squared_error(y[val_i], pred)
rmse = np.sqrt(mse)

print(f"MAE  {mae:.2f}")
print(f"MSE  {mse:.2f}")
print(f"RMSE {rmse:.2f}")
```

Output:

```text
MAE  65.07
MSE  5669.89
RMSE 75.30
```

**Say it in simple words:** "If we give every patient the same number, we are wrong by about 65 points on a
typical patient. RMSE is 75.3. This is the score to beat."

Training RMSE is 76.52, and validation RMSE is 75.30. Validation is a little *better* here. This is not a
mistake. The validation patients in this split are slightly less spread out. For this simple model, small
differences like this come from chance.

### 7.11 Compare the mean and the median on our data

| Baseline (learned on train) | Validation MAE | Validation RMSE |
|---|---|---|
| mean = 153.1 | 65.07 | 75.30 |
| median = 143.0 | 62.71 | 74.79 |

Wait. We proved that the mean gives the smallest squared error, but here the median has a smaller RMSE.
Is the proof wrong? **No.** The proof is true for **the rows used to compute the number**. On the training rows,
the mean wins: 76.52 against 77.19. The validation rows are different rows, and their mean (144.29) is nearer
to 143.0 than to 153.1. This is a favourite interview trap.

### Think and discuss
1. Errors are 2, 2, 2, 2. Compute MAE and RMSE. Then change them to 0, 0, 0, 8. What happens to each?
2. Can RMSE be smaller than MAE?
3. If every true score and every prediction is multiplied by 10, what happens to MAE, MSE and RMSE?

> **Key notes**
> - Error = true − predicted.
> - MAE and RMSE use the target's unit. MSE uses the squared unit.
> - Best constant for squared error: mean. For absolute error: median.
> - The guarantee holds on the data used for fitting, not on new data.

---

## 8. Your tools: what, why, where and when

### Why this matters
A library is code that other people wrote and tested. A good engineer does not only know **how** to call it.
They know **why** it is there, **when** to use it, and when **not** to.

### Where each tool works in the project
```text
Question → Data → Look → Split → Model → Measure → Test the code → Save → Serve
 (people)  pandas  pandas  numpy    scikit-  scikit-    pytest        joblib  FastAPI
                   matplotlib or    learn    learn,                   (later) (later)
                           sklearn           numpy
```

### 8.1 NumPy: fast maths on arrays
- **What:** the array (`ndarray`) and fast operations on all its values at once.
- **Purpose:** calculate with many numbers without slow Python loops.
- **Why:** values of one type are stored close together, and the heavy work runs in compiled code.
- **When:** maths, building an algorithm from scratch, random numbers with a seed, vectors and matrices.
- **When not:** mixed tables with column names and missing values (use pandas).
- **Today:** `np.random.default_rng`, `permutation`, `mean`, `median`, `abs`, `sqrt`, `argsort`.
- **Common mistake:** shapes `(n,)` and `(n, 1)`. If you subtract them, NumPy builds an `n × n` table and
  gives no error. Print `.shape` when a number looks strange.

### 8.2 pandas: tables with names
- **What:** `DataFrame` (a table) and `Series` (one column).
- **Purpose:** load, look at, clean, join and group data.
- **Why:** you work with column names, mixed types, dates and missing values.
- **When:** the first part of almost every table project. It will feel like SQL in Python.
- **When not:** data much bigger than your memory (use the database, or PySpark on Days 123–124).
- **Today:** `.shape`, `.head()`, `.dtypes`, `.describe()`, `.isna()`, `.duplicated()`, `.iloc`, `.drop()`.
- **Common mistake:** `.loc` uses **labels**, and `.iloc` uses **positions**. Our split gives positions,
  so we use `.iloc`.

### 8.3 scikit-learn: classic machine learning
- **What:** ready models, splitting tools, metrics, preprocessing and small practice data sets.
- **Purpose:** train and evaluate classic models in one common style: `fit`, `predict`, `transform`.
- **Why:** tested code, and you can change the model without changing the rest of your program.
- **When:** tables, small and medium data, baselines, regression, classification, clustering.
- **When not:** large deep learning on images, sound or text (use PyTorch or TensorFlow, from Part VI).
- **Today:**

| Name | Purpose |
|---|---|
| `load_diabetes` | A practice data set that works without the internet |
| `train_test_split` | A ready split. It makes two parts; call it twice to get three |
| `DummyRegressor` | A baseline model: mean, median or a fixed number |
| `mean_absolute_error`, `mean_squared_error` | The metrics |

- **Why did we not use `train_test_split` today?** Because you should first see how a split works inside.
  In daily work it is the normal choice. Remember that its row selection is different from our manual shuffle,
  so the scores will be different too.

### 8.4 Matplotlib: pictures
- **What:** the basic plotting library.
- **Purpose:** see the shape of data and errors.
- **Why:** two data sets can have the same mean and look completely different.
- **When:** histograms, scatter plots, error plots, charts for a report.
- **When not:** an interactive dashboard for business users (use a dashboard tool).
- **Related:** Seaborn makes statistical charts with less code. Plotly makes interactive charts.

### 8.5 pytest: check your code
- **What:** a testing tool. A test is a small function that checks that your code gives the right result.
- **Purpose:** find mistakes now, and again after every change.
- **Why:** a wrong metric gives no error message. It only gives a wrong number, and you may believe it.
- **When:** for every function that you will use again.
- **When not:** quick exploration that you will throw away.

```py
def test_mae():
    assert mae([1, 3], [2, 5]) == 1.5
```

### 8.6 joblib: save a model (later)
- **Purpose:** save a trained model to a file and load it again. **Where:** between training and serving.
- **Warning:** loading such a file can run code. **Only load files that you trust.** Also keep the same library
  versions for saving and loading.

### 8.7 FastAPI: serve a model (later)
- **Purpose:** give other programs a web address that returns predictions. **Where:** the last step.
- You already know it. Today you do not need it: there is no value in serving a baseline you have not judged.

### How to choose a library
Ask these questions:

1. What job do I need to do?
2. Can plain Python or a library I already use do it well?
3. Is it well documented and still maintained?
4. Does it fit my data size?
5. Can I explain what it does inside? (If not, study it before you trust it.)

Our versions today: NumPy 2.4.4, pandas 2.3.3, scikit-learn 1.8.0.

### Think and discuss
1. You need the total sales by month from 50 million rows in a database. pandas, SQL or NumPy? Why?
2. Why do we write MAE ourselves today if scikit-learn already has it?

> **Key notes**
> - NumPy calculates, pandas organizes, scikit-learn learns, Matplotlib shows, pytest protects.
> - Learn the idea first, then use the library.

---

## 9. Error analysis and decisions

### Why this matters
One score says **how much** the model is wrong. Error analysis says **where** and **why**.
This tells you what to do next.

### 9.1 Look at the biggest errors
```python
import pandas as pd

errors = y[val_i] - pred                          # true minus predicted
worst = np.argsort(-np.abs(errors))[:10]          # positions of the 10 largest sizes

report = pd.DataFrame({
    "row": val_i[worst],
    "actual": y[val_i][worst],
    "predicted": pred[worst].round(2),
    "error": errors[worst].round(2),
    "bmi": df["bmi"].to_numpy()[val_i][worst],
    "s5": df["s5"].to_numpy()[val_i][worst].round(2),
})
print(report.to_string(index=False))
print("mean error:", round(errors.mean(), 2))
share = (errors[worst] ** 2).sum() / (errors ** 2).sum()
print("share of squared error in these 10:", round(float(share), 3))
```

Output:

```text
 row  actual  predicted  error  bmi   s5
 428   310.0      153.1  156.9 34.6 5.37
 336   306.0      153.1  152.9 34.3 5.53
 405   281.0      153.1  127.9 37.8 5.04
 117   281.0      153.1  127.9 24.4 5.51
 116   275.0      153.1  121.9 31.8 4.88
 332   270.0      153.1  116.9 36.1 5.27
  71   270.0      153.1  116.9 29.5 4.93
 266    45.0      153.1 -108.1 20.6 3.69
 170    47.0      153.1 -106.1 24.5 3.58
 436    48.0      153.1 -105.1 19.5 3.97
mean error: -8.81
share of squared error in these 10: 0.419
```

### 9.2 Read it like a detective
1. **The biggest errors are at both ends.** Very high and very low scores are far from 153.1. A constant model
   must fail there.
2. **10 of 66 patients make about 42% of the squared error.**
3. **A clue:** the patients with very high scores often have a higher `bmi` and `s5`. The patients with very low
   scores often have lower values. For example, row 117 has a high score and a low `bmi`, so `bmi` alone will not
   explain everyone.
4. **Mean error is −8.81.** On average the model predicts 8.81 points too high **on validation**, because the
   training mean is higher than the validation mean.

> Be careful. Ten rows give you a **hypothesis** (an idea to test), not a proof. To test it, check all the
> training rows. Over the full data, the correlation with the target is 0.586 for `bmi` and 0.566 for `s5`.
> (Day 3 explains correlation. In a strict project, you compute it on training rows only.)

### 9.3 The next step on the ladder
```text
V1  mean baseline                 validation RMSE 75.30
V2  a straight line using bmi     (Day 4: you build it)
V3  more features                 (Day 7)
V4  careful features and tuning   (Day 14)
```

### 9.4 How an engineer makes a decision
A decision should have a **rule that you wrote before you saw the result**.

| Decision | Options | Our choice today | Why |
|---|---|---|---|
| Problem type | regression / classification | regression | The target is a number |
| Main metric | MAE / RMSE | **RMSE**, and also report MAE | A big miss can mean a high-risk patient is missed |
| Baseline | mean / median | **mean** | It is the matching baseline for RMSE |
| Split | random / time / group | random, seed 42 | One row per patient and no date column |
| Ship it? | yes / no | **no** | It gives everyone the same number, so it cannot rank patients |

About the median: it scored a little better on validation today. We do **not** change the rule after seeing one
small validation result. The difference is only 0.51 points, and section 5 showed that chance moves the score
much more.

### 9.5 An honest limit of our choice
The manager wants to find **high-risk patients**. A small RMSE does not promise that. Later you should also ask:
*how many of the truly high-risk patients did we find?* That question needs a limit for "high risk", chosen with
a doctor. A good engineer says what the metric does **not** measure.

### 9.6 The report for the manager
> "Today we built the simplest possible method. It gives every patient the same score and is typically wrong by
> about 65 points, on a scale from 25 to 346. It cannot tell patients apart, so it should not be used for
> decisions. It is our minimum standard. Next we test whether body mass index can reduce this error. The data
> set is small, so we will check results with more than one split."

No difficult words. It says the result, the meaning, the risk and the next step.

### 9.7 Decision log
Write each important choice in [results_log.md](results_log.md): **date, decision, options, reason, what would
change my mind.** In three months you will not remember why. The log will.

### Think and discuss
1. A new model has validation RMSE 74.9. The baseline has 75.30. Do you celebrate?
2. A new model has RMSE 2.1. What do you check first?
3. What information would make you change the main metric to MAE?

> **Key notes**
> - Look at the worst rows, then form an idea, then test the idea.
> - Write the decision rule before the result.
> - Report: result, meaning, risk, next step.

---

## 10. Practice

Do these in order. Do not open the answers early. Struggle is where you learn.

### A. On paper
Five true values: `40, 60, 80, 100, 220`.
1. Find the mean and the median.
2. Make the error table for the mean. Compute MAE, MSE and RMSE.
3. Do it again for the median.
4. Which wins on MAE? Which wins on RMSE? Explain why in two sentences.

### B. From scratch
Open [practice.py](practice.py). Fill in the six functions. Use NumPy, but **do not** use
scikit-learn there. Then run this from the project folder:

```text
venv\Scripts\python.exe -m pytest plan120/part_01_start_here/chapter_01_ml_workflow -v
```

All the tests fail at the start. That is normal. Make them pass one at a time.

### C. With the library
In a new file `run.py` in this chapter folder`, load the data, split it with **your** function, fit
`DummyRegressor`, and compare **your** MAE and RMSE with scikit-learn. They must match. With seed 42 you should
get a validation RMSE of 75.30.

### D. Find the bugs
This code has **four** problems. Find them, say what harm each one does, and fix them.

```py
X = (X - X.mean()) / X.std()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
baseline = y.mean()
for k in [1, 3, 5, 7, 9]:
    score = evaluate(k, X_train, y_train, X_test, y_test)   # keep the k with the best score
print("final score:", best_score)
```

### E. Open problem (discovery)
A company manager says: *"Use AI to find wrong payslips before we pay salaries."*
Write: (1) five discovery questions, (2) a one-paragraph specification, (3) a data map with six columns,
(4) a baseline that uses **no ML**, (5) which mistake costs more, and why, (6) how you would split the data.

---

## 11. Interview ladder

Answer **out loud**, in your own words. Aim for 30–90 seconds each. Then read the answers.

### Level 1 — Basic
1. What is machine learning? How is it different from normal programming?
2. What is the difference between regression and classification?
3. Why do we need train, validation and test sets?
4. What is a baseline, and why do you need it?
5. Define MAE, MSE and RMSE.

### Level 2 — Applied
6. When do you choose RMSE, and when MAE?
7. What is data leakage? Give two examples.
8. Why must you set a random seed? Does a seed make your result more *correct*?
9. How do you decide whether a column may be a feature?
10. Why do you split before you fill missing values?

### Level 3 — Real situations
11. Validation error is lower than training error. What are possible reasons?
12. Your model is excellent in testing and bad in real use. How do you search for the cause?
13. You have 12 monthly payslips for each employee. How do you split them?
14. The manager asks for "95% accuracy" for a number prediction. What do you say?
15. Your model beats the baseline by 0.4 points. What do you do?

### Level 4 — Break level (hard follow-ups)
16. Prove that the mean minimizes squared error.
17. Why does the median minimize absolute error? What happens with an even number of values?
18. The mean is the best constant for squared error. How can the median still have a lower validation RMSE?
19. Can RMSE be smaller than MAE? Prove your answer. When are they equal?
20. You looked at the test set 30 times while improving a model. What happened, and what can you do now?
21. One row has a huge error. Do you delete it? What do you need to know first?
22. Your data has 100 rows and 5,000 columns, and your validation score is wonderful. What do you suspect?

---

## Chapter summary

### One-page notes
```text
THE ROAD
Wish → Question → Data map → Look → Split → Baseline → Metric → Errors → Decision → Next version

IDEAS
Model      a rule learned from examples
Baseline   the simple method that every model must beat
Leakage    information that the model should not have during training

EQUATIONS
eᵢ   = yᵢ − ŷᵢ
MAE  = (1/n) Σ|eᵢ|          best constant: median
MSE  = (1/n) Σ eᵢ²          best constant: mean
RMSE = √MSE

RULES
Split first. Learn from train only. Choose on validation. Touch test once.
Choose the metric before you compare models.

TODAY'S NUMBER
Mean baseline, seed 42: validation RMSE 75.30, MAE 65.07
```

### New words

| Word | Simple meaning |
|---|---|
| Feature | An input column |
| Target | The answer we want to predict |
| Model | The learned rule |
| Training | Learning the rule from data |
| Baseline | A very simple method used for comparison |
| Metric | A number that measures quality |
| Seed | A start number that makes random steps repeatable |
| Leakage | Using information that would not honestly be available |
| Discovery | Finding the real question before building |
| Data map | A list of every column: source, meaning, type, time, role |
| Hypothesis | An idea that still needs a test |

### ✅ Done checklist
- [ ] I can explain ML to a person who does not program.
- [ ] I wrote a specification for my own problem.
- [ ] I made a data map with the time question.
- [ ] I computed MAE, MSE and RMSE by hand (practice A).
- [ ] All tests pass (practice B).
- [ ] My result matches scikit-learn (practice C).
- [ ] I found the four bugs (practice D).
- [ ] I can prove why the mean gives the lowest squared error, without looking.
- [ ] I can say what each library is for and when not to use it.
- [ ] I wrote my first results and decisions in [results_log.md](results_log.md).
- [ ] I answered at least 18 of the 22 interview questions out loud.

When every box is ticked, tick **Day 1** in
[the book](../../../notes/ai_ml_book/part1_start_here.md#day-1). Tomorrow (Day 2) you learn to describe data with
statistics.
