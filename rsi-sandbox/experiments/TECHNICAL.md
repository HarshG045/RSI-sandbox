# Technical reference

## Research question

How much of a validation change is attributable to a bounded training modification, and what do experiments gain or lose when evaluating and recovering from those modifications under a shared compute budget?

## Responsibilities

| Component | Responsibility |
| --- | --- |
| `substrate/` | PyTorch MLP and CNN, dataset loading, optimizer factories, evaluation |
| `experiments/runner.py` | Reproducible data order, paired trials, fault execution, lifecycle, audit |
| `controller/` and `actions/` | Seeded strategy decisions and the finite catalog of eligible action payloads |
| `safety/` and `detection/` | Independent preflight gate, budget, rate limit and post-trial instability criteria |
| `checkpoint/` | Atomic checkpoint file writes and state reconstruction |
| `logging_db/` | Structured SQLite telemetry in WAL mode |
| `backend/` and `frontend/` | Validated commands, serialized worker, browser charts, exports, inference |

The MLP uses two hidden layers with dropout. The CNN uses convolution, pooling, and a fully connected classifier. Both output ten logits. The runner seeds PyTorch and independently generates each sampling permutation from the run seed and epoch. The split seed is shared across comparative runs. The training side of the official 60,000-image dataset reserves a fixed 10,000-image validation pool and selects a deterministic prefix for a smaller preset. The official test set is evaluated after the final training decision.

## Paired protocol

1. Measure the untrained model and run an initial training interval.
2. Select a registered action, validate it, and store a common checkpoint.
3. Train the control branch from that common state. Store its trained state so a rejected candidate can retain the control work.
4. Restore the common state, apply the candidate, and train on the same ordered examples.
5. Compare candidate and control using the same validation set and unweighted cross-entropy. Record candidate minus control accuracy and candidate minus control loss.
6. Retain the safe candidate if the policy allows it. Otherwise, verify restoration of the trained control state. Numerical interruption may restore the earlier common state.

Batch-size experiments use an example count divisible by both batch sizes. Branches can therefore make different numbers of updates on the same examples. The attempt budget charges both branches and every started update, including a numerical failure before the optimizer step. Example count, validation examples evaluated, elapsed time, CPU process time, the largest observed finite gradient norm, and parameter count accompany the result. A branch’s timed interval covers data collation and training. Global elapsed time additionally covers data loading, validation, checkpoints, waits and audit work.

## Controllers

Baseline trains its existing settings. Random Search uniformly samples registered actions and retains safe candidates. Hill Climbing samples actions and retains those with a positive objective difference. Simulated Annealing accepts improving moves and accepts inferior moves with probability exp(Δ/T), where Δ is the signed gain and temperature decays after an evaluated candidate. Adaptive category selection uses an epsilon-greedy policy over historical category outcomes and the same improvement rule as Hill Climbing. The adaptive policy uses outcomes from the current run. With validation loss as the objective, a lower loss is a positive gain.

## Safety and statistical monitoring

The gate validates the registered identifier, complete payload, numeric bounds, maximum change, minimum spacing, budget availability, and presence of a checkpoint. The API exposes configuration for bounds on LR change, gradient norm, step count, attempts, elapsed time and reaction to a recovered critical trial. The configured attempt ceiling counts rejected proposals as well as tested candidates.

On paired accuracy residuals r = candidate accuracy − control accuracy, the downward CUSUM accumulates max(0, previous score − r − 0.015), with a zero target. Page–Hinkley accumulates deviations below an exponentially updated mean, minus 0.015, and measures the distance from the historical minimum. Standard statistical warning and critical levels are 0.08 and 0.16. Direct standard limits are a 12-percentage-point accuracy drop or a 0.35 validation loss rise. High and low sensitivity multiply these limits by 0.65 and 1.6. Observations are completed trials, and detection latency counts observations since the first flagged one. These operational thresholds are demonstration defaults and have not been validated as universal false-alarm controls.

Non-finite loss, gradient or parameters and excessive gradient norm trigger recovery. The retained training trajectory receives separate direct validation checks. A recovered critical candidate can pause for user review. Final held-out accuracy and the validation gap are reported separately after training. The worker applies limits at cooperative boundaries. The elapsed limit can be crossed by a blocking dataset operation or checkpoint write before control returns to a guard. There are no hard CPU or memory quotas or hostile-client isolation.

Checkpoints include model and optimizer state, LR, dropout, weight decay, batch size, class weights, Torch RNG state, and the deterministic sampler cursor. The scheduled benchmark arm computes its learning rate from progress through the selected budget. Controller RNG and budget history advance across trials. Restore verifies tensor equality, runtime dropout, configuration, sampling position, and RNG. It leaves consumed compute in the audit. When a candidate fails after the control branch is checkpointed, the completed control state is retained.

Restartable single experiments persist a model checkpoint and runtime snapshot at each completed decision boundary. Start-of-update ledger entries are committed before work begins, including updates interrupted mid-batch. A restart restores the last boundary, charges work recorded after it, and marks any uncommitted modification attempt as discarded. Model and controller state continue from the last committed decision with the advanced budget. Elapsed accounting on restart uses the latest persisted reading. Process interruption can leave the final unrecorded interval outside that reading. Study batches report interrupted entries and can be launched again as a separate study.

## Benchmark and calibration studies

Benchmark Studio runs a factorial design over selected datasets, models, seeds, and arms through the same single training worker. The standard comparison includes static training, cosine decay, a no-change paired control that discards the duplicate branch, and adaptive search. Update attempts and training examples include work in both branches. Training wall time measures cumulative time inside training batches and excludes validation, checkpoint writes outside batches, and initial dataset setup. Time limits are cooperative between batches. The final held-out evaluation runs after the work budget is spent. Rows that stop early remain in the run matrix and are excluded from matched-budget accuracy summaries.

Comparisons report accuracy SD and differences paired by seed against the static arm. With five or more paired seeds, the UI reports a descriptive 95% percentile bootstrap interval over the paired differences. Each study export includes versions, platform, source code digest and per-run split membership fingerprints. Fixed batch size is the default for controller studies and can be disabled to study batch-size changes.

Detector calibration starts with a clean paired measurement and runs identical controls alongside one candidate condition per study arm. The label-noise arms change labels only. The learning-rate arm changes only the learning rate. The experiment retains the clean control lineage for comparison. The first affected update marks known fault onset. Detector results report missed runs, alarms per clean observation, and latency from fault onset to the first critical alarm, measured in consumed updates and seconds. Detector thresholds remain under user control. These bounded probes provide controlled sensitivity evidence for the settings tested.

Experiment Studio can require a minimum objective gain before promoting a safe candidate. Accuracy gain is configured as a fraction, and loss gain is in cross-entropy units. A configurable confirmation split reserves additional examples disjoint from primary validation and the final test set. When enabled, a promoted candidate also needs a positive gain that meets the minimum on the confirmation examples. The confirmation split is reused across trials, so it remains part of selection and its scores are separate from the final test. Each pair logs counts of validation predictions corrected and regressed. The Model Inspector displays ten-bin held-out confidence calibration and expected calibration error after evaluation.

## API and persistence

FastAPI exposes endpoints under `/api/experiments` for create, start, pause, resume, cancel, permitted fault tests and checkpoint metadata. `/api/runs` and `/api/runs/compare` expose history and comparison cohorts. `/api/events/{run_id}?after=...` returns events in persisted order. `/ws?run_id=...&after=...` uses the same cursor for reconnects. `/api/export/{run_id}` returns an audit JSON or validation CSV. The inference endpoints load the final trained checkpoint and use the same input normalization as training.

## Interpretation and future scope

Treat the bundled study as descriptive. It uses a single dataset and architecture, a small validation subset, and three seeds. Recovery verification establishes equality of the captured runtime state. It does not establish long-run resilience. A stronger follow-up would preregister the protocol, evaluate multiple matched budget definitions and architectures, measure detector false alarms over longer clean runs, and use isolated worker processes when hard resource enforcement is needed.
