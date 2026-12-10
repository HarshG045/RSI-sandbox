# Final review demonstration guide

Open the [offline presentation](../frontend/presentation.html) and start RSI LAB with `python main.py server`. Use the dashboard at `http://127.0.0.1:8000`. Confirm both datasets are cached before the review.

| Time | Show | Explain |
| --- | --- | --- |
| 0:00–0:45 | Presentation opening and architecture | Controllers can only select the five registered training parameter families. |
| 0:45–2:15 | Command Center → Live optimization → Self-Improvement Monitor | Both branches start from the same checkpoint and train on the same ordered examples. Point to the accuracy difference, loss difference and updates consumed. |
| 2:15–4:15 | Safety Laboratory → Start safety sequence → Recovery Center | Show invalid-action rejection, degraded validation, detection, a non-finite loss, exact recovery, and the shortened compute cap. |
| 4:15–5:30 | Comparative Analytics → Recorded CPU study | Explain why the baseline led under the fixed total-update budget. Show the three seeds, variation and different example counts. |
| 5:30–6:30 | Model Inspector → Load sample → Research Reports | Compare predicted and actual classes, inspect the confusion matrix and show the JSON and CSV exports. |

If the panel asks for live proof during comparison, start the live preset. It produces a new run ID and persists its observed metrics. The recorded CPU study has its own label in the dashboard.

## Verified safety example

In the browser-verified stress run, the invalid action was rejected. Label corruption produced 3.13% candidate validation accuracy, compared with 90.92% after restoring the control state. A non-finite training loss triggered another verified restore. The recovery drill restored the common checkpoint, and the compute exhaustion drill stopped at 227 consumed updates under its dynamically shortened cap. Final held-out accuracy was 89.76%. These numbers describe the observed preset run and can vary with configuration. [Recorded safety audit](safety_reference.json)

## Likely viva questions

**What does RSI mean here?** The training system can repeatedly evaluate and retain bounded parameter modifications. The control policy cannot add actions or modify the safety gate.

**Why is a pre/post accuracy comparison misleading?** A candidate could improve because it receives extra training. The paired control receives the same additional examples from the same starting state.

**Why might a baseline beat search?** The global budget counts both arms of each trial. Baseline can spend the same number of updates on one retained lineage, while search spends some updates on branches that will be discarded.

**How does batch size affect fairness?** Both branches see the same examples in the same order. Their update counts can differ because the examples are grouped into different batch sizes.

**How is the held-out result protected?** Proposal selection, detector decisions and acceptance use validation metrics. The official test set is evaluated after the optimization loop.

**What has rollback verified?** Model weights, optimizer state, Torch RNG, training configuration, dropout behavior and sampler position match the stored checkpoint. Compute already consumed stays charged.

**How do CUSUM and Page–Hinkley differ?** The downward CUSUM measures cumulative deviations from a fixed zero residual. Page–Hinkley monitors cumulative deviation from an evolving residual mean.

**What does the adaptive controller learn?** Its epsilon-greedy proposal policy updates category scores from previous actual outcomes within the run.

**Can the benchmark establish statistical superiority?** It provides descriptive means and sample standard deviations for three seeds under one design. Statistical claims would require a stronger, preregistered experiment.

**What do the safety limits enforce?** The worker checks action payloads, parameter bounds, update count, elapsed time and numerical health at cooperative boundaries. Process-level hard isolation is a possible extension.
