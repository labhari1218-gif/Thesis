# Fact-or-Fiction: The Story of This Codebase

> This is the version to read if you do not have prior background.
> It explains the repository as a sequence of project questions and project answers.
> When old markdown and code disagree, this document follows the code and the saved run artifacts.

---

## 1. Start Here: What Is This Project Trying To Do?

This project starts with one simple FactKG question:

> Given a claim, can we use DBpedia evidence to decide whether the claim is supported or refuted?

Everything in this repository is one attempt or another at answering that question.

The codebase grew in stages:

```text
FactKG claim
  -> retrieve DBpedia subgraph
  -> try a baseline
  -> notice the evidence is noisy
  -> build Component 1 to score evidence
  -> build Component 2 to reason over A / S / C
  -> build Component 3 to learn that behavior
  -> add validation, routing, and stress-test tasks
```

So the repo is not one clean app.
It is the research story of how the project kept asking:

1. Can a simple baseline already solve FactKG well?
2. If not, what is wrong with the retrieved evidence?
3. If evidence is noisy, can PV and ESM clean it up?
4. If A is weak or disconnected, can M1 or M2 recover useful structure?
5. Can PV-aware reasoning beat the old baselines?

---

## 2. The Cast Of Characters

These are the project terms that matter most.

### FactKG

This is the claim dataset.
Each item gives the claim text, label, and entity set.

### DBpedia

This is the large knowledge graph used during subgraph retrieval.
The full DBpedia graph is too large to reason over directly, so the code builds a small local subgraph per claim.

### Subgraph

This is the local claim-specific evidence graph retrieved from DBpedia.
It is the raw evidence pool for both the baseline branch and the newer components.

### PV

PV means premise validation.
In this repo, PV scores how each retrieved triple behaves against the claim:

- does it support?
- does it contradict?
- is it neutral or uncertain?

### ESM

ESM means evidence state manager.
It uses the PV signal to partition evidence into three project-specific pools:

- `A`: active evidence
- `S`: suspended evidence
- `C`: counter evidence

### A / S / C

These three pools are the center of the newer pipeline.

- `A` is what the system currently trusts enough to reason with
- `S` is not thrown away, but parked for possible bridge rescue
- `C` is the contradiction pool that should not be lost

### M1 / M2 / M3

These are the Component 2 reasoning modes.
The exact code differs by file, but the big idea is:

- reason over the A / S / C structure
- recover useful bridge evidence from S when needed
- add abstention and rationale logic

### PV-QAGNN

This is the Component 3 idea:

> Take the A / S / C logic from the heuristic pipeline and turn it into a trainable QA-GNN style model.

### T3.6 / T6 / T7

These are later evaluation or orchestration tasks inside Component 3:

- `T3.6`: validation comparison
- `T6`: routing
- `T7`: larger evaluation bundle

Important: some of these runners default to synthetic smoke mode, so not every metric file in `runs/` is a real end-to-end benchmark.

---

## 3. The Whole Story In One Diagram

```text
                            ROOTLINE / BASELINE STORY

FactKG claim
  -> retrieve_subgraphs.py
  -> datasets.py
  -> run_stuff.py
  -> models.py
  -> BERT or QA-GNN
  -> prediction


                         THESIS / COMPONENT STORY

FactKG claim
  -> retrieve_subgraphs.py
  -> verbalize triples
  -> PV scores each triple
  -> ESM splits triples into A / S / C
  -> Component 2 reasons over A / S / C
  -> recover bridge-like triples from S if needed
  -> abstain or predict
  -> Component 3 tries to learn this behavior with PV-QAGNN
  -> later modules validate, route, and stress-test the pipeline
```

If you remember only one thing, remember this:

> The older code asks, "Can a baseline solve the claim?"
>
> The newer code asks, "Can we first decide what kind of evidence we have, then reason more carefully?"

---

## 4. Question 1: What Did The Project Try First?

### Question

If we retrieve a subgraph for each claim, do we already get good performance with a baseline?

### Answer

Yes. The project started with strong baseline-style systems:

- BERT without evidence
- BERT with retrieved subgraphs
- QA-GNN with retrieved subgraphs
- ChatGPT prompting experiments

These are mainly the root-level files:

- `run_stuff.py`
- `datasets.py`
- `models.py`
- `train.py`
- `evaluate.py`
- `run_chatgpt.py`

### The baseline intuition

The baseline branch says:

```text
claim
  + optional subgraph
  -> encode
  -> classify SUPPORTED / REFUTED
```

This branch does not yet explicitly separate:

- support evidence
- contradiction evidence
- uncertain bridge evidence

It just takes the claim and whatever graph context is available.

### What result bar does this repo treat as the baseline to beat?

Two numbers appear in the repository's saved comparison artifact:

- `published_sota_overall_accuracy_pct = 86.82`
- `internal_bert_baseline_accuracy_pct = 93.49`

These are stored in:

- `runs/t33_tmux_20260215_095704/sota_comparison_check.json`

So, inside this repo's own comparison logic, the practical baseline bar is:

```text
Published SOTA reference: 86.82%
Internal BERT baseline reference: 93.49%
```

### What did the paper-era root README treat as the best-performing baseline configuration?

The root `README.md` presents:

- BERT single-step as the best-performing model in that original setup

So the project story begins from a strong place:

> The baseline branch is not weak.
> It already has a high bar.

---

## 5. Question 2: If The Baselines Are Strong, Why Build Component 1?

### Question

If the baseline already works, what is still wrong?

### Answer

The retrieved subgraph is noisy.

That is the central problem the newer code notices.

For one claim, the retrieved subgraph can contain:

- clearly supportive triples
- clearly contradictory triples
- useful but uncertain bridge triples
- irrelevant or weak triples

The baseline branch mostly mixes them together.

Component 1 is the project saying:

> Before reasoning over the graph, first ask what role each triple plays.

### Component 1 flow

```text
claim + retrieved triples
  -> verbalizer
  -> PV scorer
  -> ESM partition
  -> A / S / C pools
  -> sufficiency summary
```

### Files that do this

- `scripts/run_component1_pv_esm.py`
- `src/component1/evidence.py`
- `src/component1/verbalizer.py`
- `src/component1/pv.py`
- `src/component1/esm.py`
- `src/component1/logging_utils.py`

### The intuition in project language

Component 1 asks:

1. Which triples should enter `A` right now?
2. Which triples belong in `C` because they strongly contradict?
3. Which triples should stay in `S` because they may become useful later?

This is a major change in logic.

The old branch says:

```text
all retrieved evidence -> model
```

Component 1 says:

```text
all retrieved evidence
  -> score each triple
  -> split by role
  -> only then reason
```

### What do the saved Component 1 results say?

From:

- `logs/component1/val/summary.json`

the validation summary contains:

```text
num_claims            = 12,491
mean_A                = 9.21
mean_S                = 10.81
mean_C                = 1.82
mean_esi_geom         = 0.3760
mean_coverage_A       = 0.7729
mean_connectivity_A   = 0.4096
has_counter_rate      = 0.4645
mean_cr_at_5          = 0.3638
mean_rpi_at_5         = 0.0085
```

### What do these numbers mean in plain project terms?

Ask the project:

> What did Component 1 discover about the evidence?

The answer is:

1. `A` is not tiny.
   - on average there are about `9.21` active triples per claim

2. `S` is even larger.
   - on average there are about `10.81` suspended triples per claim
   - this means the system often says, "I am not throwing this away, but I am not trusting it yet"

3. `C` is present often enough to matter.
   - `has_counter_rate = 0.4645`
   - almost half the validation claims have contradiction evidence that the project wants to preserve

4. `A` covers entities better than it connects them.
   - `mean_coverage_A = 0.7729`
   - `mean_connectivity_A = 0.4096`

That is a very important project insight:

> A alone often knows many of the right entities, but it does not always connect them into a good reasoning path.

This single observation is one of the reasons Component 2 exists.

---

## 6. Question 3: Why Does Component 2 Exist?

### Question

If Component 1 already made A / S / C, why not just classify from A?

### Answer

Because `A` can still be structurally weak.

Component 2 is the project asking:

> If A is incomplete or disconnected, can we reason over it anyway, and can we recover the right bridge evidence from S?

This is where the code becomes explicitly graph-structural.

### Component 2 flow

```text
A / S / C
  -> build reasoning graph
  -> support/refute reasoning
  -> check graph weakness
  -> rescue bridge-like triples from S if needed
  -> abstain or predict
```

### Files that drive this

- `src/component2/run_m1.py`
- `src/component2/run_m2.py`
- `src/component2/run_m3.py`
- `src/component2/reasoner.py`
- `src/component2/recovery.py`
- `src/component2/anchor_selector.py`

### The intuition in project language

Component 2 says:

- do not treat all evidence as one undifferentiated graph
- keep support and contradiction behavior visible
- if the current active graph is missing a bridge, try to recover it from S
- if confidence is bad, allow abstention instead of pretending certainty

### What do the saved Component 2 runs say?

There are multiple `logs/component2/m3/.../summary.json` snapshots.
They show that Component 2 was actively iterated.

One 100-claim summary says:

```text
aurc                 = 0.1534
num_claims           = 100
num_recovered        = 50
num_faithful_claims  = 3
```

Another earlier 100-claim summary says:

```text
aurc                 = 0.9662
num_claims           = 100
num_recovered        = 0
num_ppr_not_converged = 100
```

### What is the project-level meaning of that?

Ask the project:

> Did Component 2 work immediately?

No.

The logged summaries show iteration, not one final stable answer.

The story looks like this:

1. early M3 runs had convergence or recovery problems
2. later M3 runs show recovery actually happening
3. the codebase reflects that debugging and refinement path

So the honest reading is:

> Component 2 is a real reasoning prototype with bridge recovery logic,
> and the logs show progress,
> but it is still part of an evolving research pipeline rather than a finished settled system.

---

## 7. Question 4: Why Build Component 3 If Component 2 Already Reasons?

### Question

If M1 / M2 / M3 already encode the project logic, what is missing?

### Answer

Component 2 is mainly a structured reasoning prototype.
Component 3 tries to learn the same ideas in a trainable model.

This is the Component 3 question:

> Can PV-aware QA-GNN learn the A / S / C logic instead of relying only on hand-built reasoning steps?

### Component 3 flow

```text
claim + subgraph + PV signals
  -> PV-aware dataset
  -> PV-QAGNN
  -> staged training
  -> validation / test metrics
```

### Files that matter most

- `src/component3/pv_dataset.py`
- `src/component3/pv_qagnn.py`
- `src/component3/run_train.py`
- `src/component3/router.py`
- `src/component3/run_validation.py`
- `src/component3/run_component7.py`

### The intuition

Component 3 tries to convert this:

```text
PV + ESM + recovery rules
```

into this:

```text
a trainable model that learns from PV-aware graph structure
```

So Component 3 is the "make it learnable" stage of the project.

---

## 8. Question 5: Did Component 3 Beat The Baselines Yet?

### Question

Did the trainable PV-QAGNN branch beat the old baseline branch in the saved runs?

### Answer

Not in the current real recorded full run.

This is the clearest result in the repository right now.

### The strongest full-run result artifact I found

From:

- `runs/t33_tmux_20260215_095704/metrics.json`
- `runs/t33_tmux_20260215_095704/sota_comparison_check.json`

the recorded full run says:

```text
overall test accuracy                  = 48.6451%
published SOTA reference               = 86.82%
internal BERT baseline reference       = 93.49%
beats published SOTA?                  = false
beats internal BERT baseline?          = false
```

### What happened during that run?

The same run logs:

```text
stage1 best validation accuracy = 22.8
stage2 best validation accuracy = 22.8
test overall accuracy           = 48.6451%
```

That means the full current training path is present, but not yet competitive.

### Is there any sign that the training pipeline itself works mechanically?

Yes, but only as a smoke-style sanity signal, not as a final success claim.

From:

- `runs/t33_smoke_post_review_20260215/metrics.json`

the two-stage smoke run logs:

```text
stage1 best validation accuracy = 87.0
stage2 best validation accuracy = 87.0
```

That says:

> the training code can run and produce sensible-looking stage metrics

but it does **not** mean:

> the full Component 3 system has beaten the baseline

So the honest project answer is:

```text
Component 3 exists
Component 3 trains
Component 3 is not yet the winning final model in the saved full run
```

---

## 9. Question 6: Then What Are T3.6, T6, And T7 Showing?

### Question

If some later metrics look very strong, should we read them as final benchmark wins?

### Answer

Not by default.

The code itself says that some of these later runners default to synthetic smoke mode.

### T3.6

`src/component3/run_validation.py` defaults to:

```text
use_synthetic_metrics = True
```

and its saved smoke output:

- `runs/t36_smoke_20260214/metrics.json`

reports this summary:

```text
bert_baseline overall_accuracy_mean  = 0.9301
qagnn_baseline overall_accuracy_mean = 0.9038
pv_qagnn overall_accuracy_mean       = 0.94193
best_model                           = pv_qagnn
mode                                 = synthetic_smoke
```

### T7

`src/component3/run_component7.py` also defaults to:

```text
use_synthetic_metrics = True
```

and the saved output:

- `runs/t7_smoke_20260214_v2/metrics.json`

explicitly says:

```text
mode = synthetic_smoke
```

### T6

The routing artifact:

- `runs/t6_smoke_20260214/metrics.json`

is also a smoke-style routing output, not a final real benchmark claim.

### So how should you read these tasks?

Ask the project:

> Are T3.6, T6, and T7 useless?

No.

They are useful for:

- testing orchestration
- checking reporting format
- comparing variants in a controlled synthetic way
- validating that the later project logic is wired together

But they are **not** the same thing as:

> a real end-to-end, fully trained, baseline-beating result on FactKG

That distinction matters.

---

## 10. Question 7: What Is The Real Logic Of The Whole Repository?

If we turn the entire codebase into one conversation with itself, it sounds like this:

### Q: What is the input?

A: A FactKG claim with entities, plus a DBpedia graph from which we can retrieve a local subgraph.

### Q: What did we do first?

A: We trained baseline models from the root pipeline:

- BERT
- QA-GNN
- ChatGPT evaluation side path

### Q: What problem did we notice?

A: Retrieved subgraphs contain mixed evidence.
Some triples should be trusted.
Some should be flagged as counter evidence.
Some should be suspended for possible recovery.

### Q: What did we build next?

A: Component 1, which creates `A`, `S`, and `C` using PV and ESM.

### Q: What did Component 1 teach us?

A: `A` often covers much of the claim, but it is not always connected enough for strong reasoning.
That is why `S` matters.

### Q: So what did we build after that?

A: Component 2, which reasons over the graph and can recover bridge-like evidence from `S`.

### Q: Why was that still not enough?

A: Because a hand-built reasoning pipeline is not yet the final learned model we want.

### Q: What is Component 3 trying to do then?

A: Learn the same PV-aware graph logic in a trainable QA-GNN style model.

### Q: Has that final step won yet?

A: Not in the recorded full run.
The strongest real full-run artifact currently underperforms both the internal BERT baseline and the published SOTA reference.

That is the current honest state of the project.

---

## 11. One Claim Walking Through The Whole Codebase

Here is the project as one claim moving through the repo.

```text
Claim arrives from FactKG
  -> entity set is known

retrieve_subgraphs.py
  -> pull a local DBpedia subgraph around those entities

Now the project splits into two possible stories:

Story A: baseline branch
  -> datasets.py
  -> models.py
  -> run_stuff.py
  -> BERT or QA-GNN predicts directly

Story B: component branch
  -> verbalizer turns triples into premise-like text
  -> PV scores each triple against the claim
  -> ESM makes A / S / C
  -> Component 2 reasons over the structured evidence
  -> maybe rescue a bridge from S
  -> maybe abstain
  -> Component 3 tries to train a model that learns the same kind of behavior
```

This is the whole repo in one movement.

---

## 12. What Should You Believe Right Now?

Here is the short version with no ambiguity.

### Things that are clearly real in the codebase

1. The baseline pipeline is real and complete.
2. Component 1 is real and has large-scale logged summaries.
3. Component 2 is real as an experimental reasoning pipeline with multiple logged iterations.
4. Component 3 is real as code and training machinery.

### Things the repository evidence supports

1. The project moved from plain baselines to evidence-role-aware reasoning.
2. Component 1 found that active evidence coverage is decent, but active connectivity is much weaker.
3. That gap is one of the main reasons bridge recovery appears in Component 2.
4. The current saved full Component 3 run does not beat the baseline bar.

### Things that should be read carefully

1. Some old markdown files are stale.
2. Some later evaluation tasks are synthetic smoke by default.
3. Strong-looking numbers in T3.6 and T7 are not automatically real final benchmark wins.

---

## 13. If You Want To Remember Only Three Lines

```text
The root pipeline asks: can a baseline solve FactKG?

Component 1 asks: what kind of evidence do we actually have, triple by triple?

Component 2 and Component 3 ask: once we know that, can we reason and learn better than the baseline?
```

And the current saved answer is:

```text
The project has a strong baseline, a meaningful PV/ESM evidence story,
an evolving recovery-and-reasoning story,
and a trainable PV-QAGNN story that is not yet the final winning result.
```

---

## 14. Reading Order If You Want To Study The Repo From Scratch

If you now want to read the actual code in the right order, use this:

1. `README.md`
2. `retrieve_subgraphs.py`
3. `datasets.py`
4. `models.py`
5. `run_stuff.py`
6. `scripts/run_component1_pv_esm.py`
7. `src/component1/pv.py`
8. `src/component1/esm.py`
9. `src/component2/run_m3.py`
10. `src/component2/reasoner.py`
11. `src/component3/pv_dataset.py`
12. `src/component3/pv_qagnn.py`
13. `src/component3/run_train.py`
14. `src/component3/run_validation.py`
15. `src/component3/run_component7.py`

That reading order matches the story told in this document.
