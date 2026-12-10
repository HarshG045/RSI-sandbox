# Redevelopment plan and repository audit

The original CLI and FastAPI app both route real runs through `ExperimentRunner`. The dashboard also defaults to a separate simulation. The two neural network implementations, cached MNIST and Fashion-MNIST data, seeded controllers, detector primitives and SQLite event schema can be reused. The original CSV and JSON files predate paired evaluation, so they should be treated as historical outputs with a different protocol.

1. Verify the CPU dependencies, dataset cache and existing tests. The environment has PyTorch, torchvision and FastAPI. The original tests use pytest's temporary-path fixture, whose default directory is restricted in this execution environment.
2. Correct the shared runner first. Remove held-out access during search, give class weights an effect on cross-entropy, and charge resources at training-batch boundaries.
3. Evaluate each proposal against a control branch from the same checkpoint. Match the ordered examples, account for different update counts when batch size changes and report both measured outcomes.
4. Harden the safety gate, restore runtime state and serialize controlled fault injection on the training worker.
5. Expose the experiment lifecycle, event history, results, checkpoint audit, comparisons and trained-model predictions through FastAPI.
6. Replace the simulation-first dashboard with local assets and components driven by persisted real events.
7. Verify the live, safety and comparison workflows with real CPU runs. Record the protocol, results, tests and demonstration steps.
