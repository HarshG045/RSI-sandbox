# Changelog

## Research extensions

- Added Benchmark Studio with matched update, example, and training-time budgets, scheduler and no-change controls, multi-seed comparisons, and structured study exports.
- Added graded detector calibration with isolated faults, clean observations, first-alarm delay, and misses.
- Preserved a verified control checkpoint when the candidate fails after completing the control branch.
- Added opt-in crash recovery with a persistent update ledger, configurable minimum gains and confirmation splits, paired prediction-change counts, and held-out confidence calibration.

## 2.0 · RSI LAB

- Introduced checkpoint-paired control and candidate training with matching example order and validation data.
- Connected all five action types to runtime behavior, including per-class weighted cross-entropy.
- Added reproducible CPU tracking, final-only held-out evaluation, confusion matrix, confidence distribution, and final model inference.
- Added independent payload and bounds checks, budget enforcement, numerical checks, paired CUSUM and Page-Hinkley monitoring, and persisted restoration verification.
- Added a worker-owned fault queue and five real-training stress scenarios.
- Rebuilt the FastAPI lifecycle, reconnectable WebSocket timeline, prediction, comparison, checkpoint, and export endpoints.
- Rebuilt the local dashboard with eight research views and an offline comparison record.
- Added real CPU integration tests, a comparative study reproducer, and academic presentation materials.
