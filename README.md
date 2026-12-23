# HVAC Follow-up Next-Action Policy

This is my submission for the HVAC follow-up policy take-home (the brief is in
[TASK.md](TASK.md)). The task is to decide, at each step of a conversation with
a homeowner after a technician's visit, what the assistant should do next:
wait, check in, nudge an open estimate, ask what's holding them back, offer to
schedule, bring up a membership, park the thread, or hand it to a person.

The short version: I trained a policy that looks at the value of the *whole
remaining conversation*, not just the next message. I put a few simple,
tested guardrails around it and evaluated it carefully on the historical logs.
On those logs it goes from about −13.6 points per conversation for the old
policy to about +23.2. The gain is +36.8, with a 95% confidence interval of
+33.5 to +40.0. In plain terms, opt-outs drop from roughly 25% to under 3%,
and sold estimates and booked appointments both go up by about half or more.

The full write-up, with my answers to the seven questions in the brief, is in
[submission/report.md](submission/report.md). This page walks through the
thinking behind it.

![Expected return per conversation for every policy](submission/results/figures/policy_value.png)

---

## How I read the problem

Each conversation is short: at most four decisions. At every step the policy
sees what the assistant would see in production. That includes:

- the topic and equipment;
- the season;
- what the customer last said (the "signal");
- how patient they seem;
- how many touches have been ignored;
- a few noisy scores (urgency, price sensitivity, service risk, relationship);
- the actions taken so far.

It has to return one of eight actions.

The brief is clear that the goal isn't to send more messages, and the data
backs that up. Sending the wrong message at the wrong time is expensive. An
opt-out costs −61 in the reward, by far the biggest single loss. A good
policy here is often a quiet one.

There are three things that make this harder than it first looks.

**We only ever see what happened for the action that was actually taken.** The
logs come from an older policy. If it sent a nudge, there's no way to know what
a check-in would have done in that same situation. Everything I learn, and
everything I claim about performance, has to deal with that.

**Some of the best moves don't pay off right away.** Asking a homeowner what's
holding them back earns nothing on the spot. But once the objection is out in
the open, an offer to schedule closes far more often. A model that only
optimizes the next step would never ask the question.

**Copying the old policy isn't an option.** It loses value on average. When I
trained a model to imitate it, the copy did even worse (−31.8), because it
picked up the old policy's most common habit, which was sending nudges.

## What I learned from the logs first

Before modelling anything, I spent time on the training logs to understand
what actually drives outcomes. A few findings shaped everything that came
after:

- **Opt-outs grow with pressure.** They become more likely with every turn,
  with every ignored touch, when patience runs out, and especially on
  relationship-type threads. Pushing sales on a cold or relationship thread
  destroys value.
- **Offers work when there's something to respond to.** Offering to schedule
  closes about half the time once the customer has voiced an objection
  (price, a competitor, needing to ask a spouse). With no signal, it closes
  about 11% of the time.
- **Asking about the objection works on sales threads, not relationship
  ones.** It surfaces a real objection about half the time on deal and nurture
  threads, and only around 18% of the time on relationship threads.
- **Waiting is nearly free.** It costs roughly nothing and never makes things
  worse, which makes it the natural default when nothing else clearly helps.
- **Escalation is valuable but narrow.** It's worth about +21 for an unhappy
  customer and about −19 otherwise, so it should never be a catch-all
  fallback.
- **Every action had some chance of being picked in every state.** The old
  policy was randomized, so every action has a non-zero logged probability.
  That's what makes it possible to learn from and evaluate other policies on
  these logs at all.

## The approach

### Learning long-term value

I used **Fitted Q-Iteration**, a standard offline reinforcement learning
method. For each of the eight actions, it learns an estimate of how much total
reward you can expect from this point to the end of the conversation if you
take that action now and keep acting well afterwards.

Because conversations are at most four steps long, the learning can work
backwards from the end:

1. At the last step, the value of an action is just its immediate reward.
2. One step earlier, it's the immediate reward plus the best value available
   at the next step.
3. Repeating this four times gives the exact answer for a four-step horizon,
   not an approximation.

This is what lets the policy learn that asking about an objection is worth
doing: its value includes the sale it makes possible later.

Each action gets its own gradient-boosted tree model (scikit-learn's
`HistGradientBoostingRegressor`). The inputs are only fields that are visible
at decision time: the numeric fields, one-hot encoded categories, and counts
of the actions taken so far. The same feature function is used in training
and at inference, so the two can't drift apart.

### Keeping the model deliberately simple

This was the most important design decision. When you always pick the action
with the highest estimated value, you tend to pick whichever action the model
happens to *overestimate*. That's usually an action the old policy rarely
took, where the model has little data. Bigger, more flexible models make this
worse, not better.

So the trees are small and heavily regularized:

- at most 8 leaves;
- at least 100 samples per leaf;
- a strong L2 penalty;
- a small learning rate.

I chose these settings using the same cross-fitted evaluation described
below. Every time I tried something with more capacity, it scored lower
(details in the "What didn't work" section).

### What happens when `act()` is called

The policy in [submission/policy.py](submission/policy.py) works in four
layers:

1. **Clean up the input.** The graders' simulator may not format observations
   exactly like the logs. So the policy handles odd casing (`"Unhappy"`),
   stray whitespace, NaN or infinite values, numbers and booleans sent as
   strings, and missing fields. It fills a missing value with the typical value
   from training, never an extreme one. It can also rebuild the list of
   previous actions from `history` if the observation doesn't include it. On
   all 90,298 logged observations this step changes nothing, and a test
   checks that.
2. **Guardrails.** An unhappy customer, or a service-risk score of 0.8 or
   above, always goes to a human.
3. **The learned model, within a couple of product rules.** Otherwise the
   policy picks the action with the highest estimated value among the actions
   it's allowed to take. If two actions tie, it prefers waiting.
4. **A fallback that never breaks.** If the model file can't be loaded, a
   hand-written rule policy takes over (it's decent on its own, scoring
   +15.8). If even that fails, the policy waits. `act()` never raises an
   error.

### The product rules, and why only some of them made it

Some things a business would want guaranteed, not learned. I proposed five
rules after auditing what the model was doing. I kept a rule only if it didn't
measurably hurt performance, which I defined as the lower end of its 95%
confidence interval staying above −1:

| Rule | Effect vs model alone | Kept? |
|---|---|---|
| Service risk ≥ 0.8 goes to a human | +0.18 [−0.15, +0.52] | Yes |
| No proactive touch when patience is gone and the customer is silent | +0.55 [+0.06, +1.05] | Yes |
| No membership pitch to someone without a membership | +0.36 [−0.00, +0.72] | Yes |
| Never repeat the same ask or nudge back to back | −0.13 [−0.97, +0.71] | No |
| Stop sales touches once two have been ignored | −0.34 [−1.30, +0.62] | No |

To be honest about what the kept rules do: they don't really add value, they
just don't cost any. I kept them because they're promises a business would
want to make regardless. The two I dropped sounded sensible but got in the
model's way. All of them are named switches in `policy.GUARD_RULES`, so any
rule can be turned on or off without retraining.

### What the policy actually does

I ran the final `act()` on every logged state to see what it chooses. It waits
about a third of the time, offers to schedule when an open estimate meets a
concrete objection (about 23%), brings up memberships only with members (about
20%), asks about the objection on quiet sales threads (8%), checks in early on
service threads (7%), and escalates (5%), parks (4%) or nudges blindly (2%)
rarely. If I had to sum it up in one sentence: take care of relationship
customers, find out what's blocking sales customers, close when there's
something to close, get unhappy customers to a person, and otherwise don't
bother people. The full breakdown, in product language, is
[report Q1](submission/report.md#q1-when-does-the-policy-do-what-product-language).

![Action mix by situation](submission/results/figures/action_mix.png)

## How I evaluated it

Without the simulator, the only way to score a new policy is
**off-policy evaluation**: estimating, from the old policy's logs, how a
different policy would have done. That's easy to get wrong, so I used three
estimators that fail in different ways and only trusted conclusions they
agreed on:

- **Weighted importance sampling (PDWIS)** reweights the logged conversations
  where the old policy happened to do what mine would do. It doesn't rely on
  any model, but it's noisy because few conversations match exactly.
- **The direct method (DM)** trains a separate value model for my policy and
  averages its predictions. It's stable, but it inherits whatever errors that
  model has.
- **Weighted doubly robust (WDR)** combines the two: the model's estimate,
  corrected by importance-weighted errors. It's accurate if either part is
  right. This is the headline number I report.

A few things keep the numbers honest:

- **Cross-fitting.** I split all 29,000 conversations into four folds. Each
  policy is trained on three folds and scored on the fourth, rotating through
  all four. Nothing is ever scored on data it was trained on.
- **The provided split, too.** As a second check, I trained on `train_logs`
  only and scored on `valid_logs` only, the way the brief splits them.
- **Confidence intervals everywhere,** from bootstrapping. Comparisons between
  policies are paired (same folds, same resamples), which gives much tighter
  answers than comparing two separate scores.
- **A rule fixed before looking.** I'd adopt a change only if its paired gain
  had a confidence interval above zero and the other two estimators agreed.

I also checked the evaluator against something I actually know: the old
policy's real average return is in the logs. A value model trained on three
folds predicted −12.3 on the fourth fold, against the actual −13.6. That's
about a 1-point error, compared to a 37-point improvement. On top of that,
the estimators are unit-tested on a small synthetic problem where the true
answer is known.

## Results

### Overall

The chart at the top has every policy. The submitted policy comes out ahead of
every baseline on all three estimators, and my own hand-written rule policy is
the closest competitor (+15.8). The full table, with confidence intervals for
each estimator, is in [report Section 3.2](submission/report.md#32-overall-expected-episode-return-higher-is-better).

### What it means for customers

![Customer outcomes, old vs submitted policy](submission/results/figures/customer_outcomes.png)

| | Old policy | Submitted |
|---|---:|---:|
| Opted out | 24.6% | 2.6% |
| Bought the estimate | 5.7% | 12.4% |
| Booked an appointment | 8.1% | 12.2% |
| Converted to a membership | 2.2% | 8.3% |
| Escalated to a person | 7.5% | 5.1% |
| Messages per conversation | 2.8 | 1.6 |
| Left a positive review | 4.5% | 1.2% |

One detail I like: the old policy made 1,739 escalations that lost money,
where a person got pulled in for someone who didn't need it. The new policy
would have made none of them.

### On the provided train/valid split

When trained on `train_logs` only and scored on `valid_logs` only, the policy
scores +26.2 against the old policy's −13.5. That's a gain of +39.6 [+29.4,
+49.8]. One caveat: on this single, smaller split, the importance-sampling
estimate alone puts it about level with my rule policy. The other two
estimators and the larger cross-fitted run put it clearly ahead.

### By segment

The biggest gains are on deal-track threads (+3.8 → +59.7) and price
objections (+3.2 → +56.6). The smallest are on relationship threads (−22.6 →
+7.5), which makes sense: the value there comes mostly from *not* annoying
people, rather than from closing anything. Against my rule policy it's ahead on
most segments, and statistically tied on repair-vs-replace and
install-warranty threads. All 12 segments are in
[report Section 3.3](submission/report.md#33-slices-wdr-old-policy--actual-logged-return).

## What didn't work

I tested 15 alternatives over three rounds, and none beat the model I
submitted: interaction features, bigger trees, more boosting rounds, averaging
five models, a separate model per turn, and an outcome-decomposed model. Two
lessons stood out. The outcome-decomposed model looked 8.4 points *better* on a
quick small test and came out 7.2 points *worse* on the full evaluation, a good
reminder that small samples lie. And a fully readable depth-6 decision tree
costs about 4 points, which is roughly the price of complete interpretability.

Three quite different model families all landed around 22–23. My read is that
the policy is close to what the *visible* information allows, so I stopped
tuning. Every round is in
[report Section 3.4](submission/report.md#34-model-selection-and-experiments-that-did-not-help).

## How robust it is

**Messier inputs.** I don't know how clean the graders' simulator is, so I
re-scored the policy after deliberately corrupting what it sees: noise on every
score, 40% of track hints scrambled, 10% of customer signals missed. It degrades
gradually: −0.3 points for the scrambled hints or missed signals, and −4.1 at
the heaviest score noise, where it still beats my rule policy on clean data.
Details are in [report Section 3.5](submission/report.md#35-product-rules-and-stress-tests-resultsrobustness-resultsreward_sensitivityjson).

I should mention one thing here. An earlier version of this test seemed to
show a large, significant drop of about 9.5 points under noise. When I re-ran
it, it didn't hold up. The importance-weighted estimates swing a lot depending
on which few conversations happen to match after the noise. I've noted this in
the report and used the more stable estimator for these comparisons.

**Different business priorities.** If the business values things differently
from the reward I was given, the ranking doesn't change. I tested making
opt-outs 1.5× as costly, reviews 3× as valuable, unnecessary escalations 2×
as costly, and sales half as valuable. The submitted policy came first every
time, without retraining.

**The review trade-off.** This is the one real downside. Positive reviews fall
from 4.5% to 1.2%, because the reward values a review at about +11 and an
opt-out at −61, so the policy does fewer warm check-ins. How much a review is
worth is a business decision, so I retrained the policy with reviews valued at
2×, 3×, 5× and 8×. At 3×, reviews come back to the old level (4.6%) for about
one point of overall return. A business can pick the point on that curve it
prefers.

![Review rate vs return as the review weight grows](submission/results/figures/review_tradeoff.png)

## Limitations, and what could go wrong

All of this is estimated from historical logs. It isn't a live test. Every
number about an action the old policy didn't take is inferred, and the
evaluation assumes the graders' simulator behaves like the logs. The report
covers the limits ([Q4](submission/report.md#q4-limits-of-learning-from-old-logs)),
leakage ([Q5](submission/report.md#q5-visible-fields-vs-leakage)) and failure modes
([Q6](submission/report.md#q6-three-most-likely-failure-modes)) in full. The three
failure modes I'd worry about most:

1. **The world shifts.** For example, track hints get noisier, and the policy
   starts making offers to relationship customers it thinks are deals.
2. **It's too quiet on relationship care.** That's the review trade-off above.
3. **It extrapolates badly** in situations the old policy rarely explored.

I also found and fixed a fourth while testing. A capitalized `"Unhappy"` was
slipping past the escalation guardrail. The input clean-up step fixes that,
and the tests now check that re-formatted inputs get the *right* action, not
just *a* valid one.

## If this went to 5% of real traffic

The full plan is in [report Q7](submission/report.md#q7-rolling-out-to-5-of-production-traffic).
In short: shadow mode first, then a randomized 5% test split by homeowner.
Watch opt-outs, missed escalations (target zero), support-team load, sales,
reviews and input drift daily. Beating the current system shows up within days;
confirming the offline *forecast* takes longer (about 600 treated threads for a
2-point opt-out check), and those forecast checks decide whether to expand.
Roll back at once if a safety escalation is missed. No random experimentation
on real customers: if new data is needed, randomize only between safe, nearly
equal options.

## What's in the folder

```text
README.md                 this page
TASK.md                   the original brief
ruff.toml                 lint settings
starter/                  the provided starter code and policy checker
data/manifest.json        dataset description (the logs themselves aren't included, see below)
submission/
  README.md               a shorter guide to the submission folder and every results file
  report.md               the full write-up, answering Q1–Q7
  policy.py               act(): clean input → guardrails → model within rules → fallback
  train.py                trains the model and exports it to JSON
  evaluate.py             the cross-fitted evaluation, segments, and the train → valid check
  experiments.py          every experiment round: model selection, rules, stress tests,
                          reward sensitivity, outcome rates, evaluator check, review trade-off
  structured_q.py         the outcome-decomposed model I tried and didn't use
  make_figures.py         redraws the figures from the saved results
  models/fqi_model.json   the trained model (8 small tree ensembles, about 0.5 MB)
  results/                every table and figure behind the report
  tests/                  35 unit tests
  requirements.txt        pinned numpy and scikit-learn (training and evaluation only)
```

## Running it

```bash
# Check the policy with the provided checker (needs the logs in data/)
python starter/check_policy.py --policy submission/policy.py

cd submission
pip install -r requirements.txt            # only needed for training, evaluation and the full tests
python -m unittest discover -s tests       # 35 tests, about 15 seconds
python train.py --include-valid            # rebuilds the model in about a minute, byte for byte
python evaluate.py                         # the full cross-fitted evaluation (about 45 minutes)
python evaluate.py --holdout               # the train → valid check (about 5 minutes)
python experiments.py <round>              # any experiment: selection, improvement, innovation, final,
                                           # robustness, stress, outcomes, rewards, explain,
                                           # calibration, tradeoff
python make_figures.py                     # redraws the figures (needs matplotlib)
```

**About the data:** the training and validation logs (`data/*.jsonl`, about
111 MB) aren't included. They're well over the 20 MB upload limit, and they're
your files anyway. Drop them back into `data/` to retrain, re-evaluate or run
the starter checker. The policy and model don't need them. Without the logs,
the four tests that replay logged observations are skipped and the other 31
run as normal.

**Reproducibility:** everything is seeded. Retraining produces exactly the same
model file, and the exported model matches scikit-learn's predictions to
within about 1e-5. I pinned the library versions (scikit-learn 1.8.0, numpy
2.4.2, Python 3.12) because the export step reads scikit-learn's internal tree
structure. The policy itself doesn't use scikit-learn at all.

## A few engineering notes

- **The policy runs on plain Python.** I export the trees to JSON and evaluate
  them with a small tree walker. No numpy or scikit-learn is needed at
  decision time, nothing touches the network, and each decision takes under a
  millisecond.
- **It's hard to break.** A seeded fuzz test (`tests/test_policy.py`,
  `TestFuzz`) feeds it deliberately mangled observations: missing fields, NaNs,
  wrong types, odd casing, junk history. It runs 2,000 on every test run, and I
  ran it at 80,000 (`FUZZ_N=80000`). It never crashed, never returned an invalid
  action, and escalated unhappy customers however the signal was spelled.
- **The evaluation scores the code that ships.** The evaluator calls the same
  decision function as `act()`, so the numbers are for exactly what's
  submitted.
- **The tests cover the parts most likely to go quietly wrong:**
  - the policy's behaviour on clean and messy inputs;
  - whether the evaluation estimators recover a known true value, even with a
    deliberately wrong value model (I also broke the code on purpose to make
    sure these tests would catch it);
  - whether training prefers a delayed reward over an immediate one;
  - whether the exported model matches scikit-learn;
  - whether any outcome field can leak into the features.
