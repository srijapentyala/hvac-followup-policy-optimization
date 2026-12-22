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

I ran the final `act()` on every logged state and looked at what it chooses.
Here is the behaviour in product terms:

- **It waits** about a third of the time: on cold threads, when patience is
  low, or after the useful touch has already happened.
- **It offers to schedule** (about 23% of decisions) when there's an open
  estimate and the customer has said something concrete it can respond to. It
  also makes a closing offer on the last turn of warm sales threads.
- **It brings up memberships** (about 20%) with existing, expiring or lapsed
  members on maintenance and renewal threads, and never with non-members.
- **It asks about the objection** (about 8%) on sales threads where the
  customer hasn't said anything yet, to find out what's blocking them. It
  almost never does this on relationship threads, where it rarely helps.
- **It checks in** (about 7%) early on service threads with no estimate or
  membership angle.
- **It escalates** (about 5%): always for unhappy or high-risk customers, and
  more often as the risk score climbs.
- **It parks threads** (about 4%), mostly on the last turn, when they've gone
  cold.
- **It rarely nudges blindly** (about 2%). A nudge with nothing to respond to
  is the weakest way to get a reply and carries the highest opt-out cost.

If I had to sum it up in one sentence: take care of relationship customers,
find out what's blocking sales customers, close when there's something to
close, get unhappy customers to a person, and otherwise don't bother people.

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

Expected return per conversation, higher is better:

| Policy | WDR [95% CI] | PDWIS | DM |
|---|---|---:|---:|
| Always nudge the estimate | −49.6 | −45.5 | −45.6 |
| Imitate the old policy | −31.8 | −32.0 | −29.6 |
| Always check in | −30.9 | −26.6 | −27.0 |
| Always escalate | −19.9 | −20.0 | −19.3 |
| **Old policy (actual, from the logs)** | **−13.6** | | |
| The provided simple rule | −5.9 | −6.0 | −1.7 |
| My hand-written rule policy | 15.8 | 14.8 | 14.5 |
| Learned model alone | 22.7 | 19.2 | 21.4 |
| **Submitted policy** | **23.2 [19.9, 26.4]** | **19.1** | **21.4** |

The submitted policy comes out ahead of every baseline on all three
estimators.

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

| Segment | Old | Rule policy | Submitted |
|---|---:|---:|---:|
| Deal-track threads | 3.8 | 38.9 | 59.7 |
| Nurture-track threads | −14.5 | 13.2 | 19.3 |
| Relationship-track threads | −22.6 | 4.6 | 7.5 |
| Open estimates | 1.3 | 33.3 | 49.1 |
| Service issues | −23.0 | 3.6 | 14.7 |
| First signal: price objection | 3.2 | 35.6 | 56.6 |
| First signal: unhappy | −25.0 | 17.6 | 17.6 |
| High-value estimates | 2.5 | 32.6 | 48.1 |

It's the best or tied on nearly every segment. The smallest gains are on
relationship threads. That makes sense: the value there comes mostly from
*not* annoying people, rather than from closing anything.

## What didn't work

I tested 15 alternatives over three rounds, and none of them beat the model I
submitted. I think that's worth showing, so they're all kept in
`submission/results/`. Some of the more interesting ones:

- **Interaction features** (signal × track, and so on) scored 9.5 points
  *worse*. More capacity just meant more overfitting.
- **Averaging five models** gave no gain at five times the cost.
- **An outcome-decomposed model** looked 8.4 points *better* on a quick small
  test. On the full evaluation it was 7.2 points worse, a good reminder that
  small samples lie.
- **A separate model per turn** was worse, because sharing data across turns
  helps.
- **A fully readable depth-6 decision tree** that mimics the policy costs
  about 4 points. That's roughly the price of complete interpretability, which
  is useful for a business to know.
- **More boosting rounds or bigger trees** were worse each time.

Three quite different model families all landed around 22–23. My read is that
the policy is close to what the *visible* information allows. Most of the
remaining gap comes from the customer's true type, which we never get to see.
Past that point, more tuning would mostly be fitting noise, so I stopped.

## How robust it is

**Messier inputs.** I don't know how clean the graders' simulator is, so I
re-scored the policy after deliberately corrupting what it sees. Logged
actions and rewards stay untouched, so the evaluation is still valid. Using
the direct method, which stays stable under these conditions:

| What I changed | Score | Change |
|---|---:|---:|
| Nothing (clean) | 21.4 | — |
| Noise on all scores, σ = 0.15 / 0.20 / 0.25 | 19.9 / 18.9 / 17.3 | −1.4 / −2.5 / −4.1 |
| 40% of track hints scrambled | 21.1 | −0.3 |
| 10% of customer signals missed | 21.1 | −0.3 |
| All of it at once | 19.6 | −1.8 |

It degrades gradually. Even with the heaviest noise, it stays above my rule
policy on clean data.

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

All of this is estimated from historical logs. It isn't a live test, and I
want to be upfront about what that means:

- **Counterfactuals are inferred, never seen.** Every number about actions the
  old policy didn't take rests on either importance weights (unbiased but
  noisy) or a value model (stable but possibly biased).
- **Some situations are thin on data.** The old policy rarely escalated or
  parked, so the model's views on those actions in unusual situations are
  partly guesswork.
- **It assumes the world stays the same.** The evaluation assumes the logged
  action probabilities are right, the old policy didn't use information we
  can't see, and the graders' simulator behaves like the logs.
- **It only protects what the reward pays for.** Anything the reward doesn't
  price, the policy won't look after.

On leakage: the policy uses only the current observation, plus the names of
past actions. It never sees rewards, next observations, final outcomes,
hidden simulator state or the logged action probabilities. A test checks
this.

The three failure modes I'd worry about most are:

1. **The world shifts.** For example, track hints get noisier, and the policy
   starts making offers to relationship customers it thinks are deals.
2. **It's too quiet on relationship care.** That's the review trade-off above.
3. **It extrapolates badly** in situations the old policy rarely explored.

I also found and fixed a fourth while testing. A capitalized `"Unhappy"` was
slipping past the escalation guardrail. The input clean-up step fixes that,
and the tests now check that re-formatted inputs get the *right* action, not
just *a* valid one.

## If this went to 5% of real traffic

The full plan is in the report (Q7). The outline:

- **Start in shadow mode** for a week or two: make decisions but don't send
  them. Have someone review a sample of escalations and offers.
- **Then a proper randomized 5% test** against the current system, split by
  homeowner. Log every decision, the model's values and which rule fired, so
  the next round of offline evaluation has better data.
- **Watch daily:**
  - opt-outs;
  - any unhappy customer who wasn't escalated (the target is zero);
  - escalation volume against what the support team can handle;
  - sales and bookings;
  - reviews;
  - how often the fallback kicks in;
  - whether the input scores start to drift.
- **Know what to expect.** Beating the current system should show up fast
  (opt-outs within a handful of threads). Confirming the offline *forecast*
  takes longer: about 600 threads to detect opt-outs running 2 points above
  forecast. The forecast checks are the ones that should decide whether to
  expand.
- **Roll back immediately** if a safety escalation is missed or the fallback
  rate spikes. Otherwise, use a planned sequential test, and roll back if
  opt-outs come in 2 points above forecast or sales and bookings 4 points
  below. Comparing only against the current system would be too loose: it
  already opts out a quarter of customers.
- **Explore safely.** No random experimentation on real customers. If new
  data is needed, randomize only between safe, nearly equal options, and
  never on escalation.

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
  tests/                  34 unit tests
  requirements.txt        pinned numpy and scikit-learn (training and evaluation only)
```

## Running it

```bash
# Check the policy with the provided checker (needs the logs in data/)
python starter/check_policy.py --policy submission/policy.py

cd submission
pip install -r requirements.txt            # only needed for training, evaluation and the full tests
python -m unittest discover -s tests       # 34 tests, about 10 seconds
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
the four tests that replay logged observations are skipped and the other 30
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
- **It's hard to break.** I fed it about 78,000 deliberately mangled
  observations: missing fields, NaNs, wrong types, odd casing, junk history.
  It never crashed and never returned an invalid action. Unhappy customers
  were escalated however the signal was spelled.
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
