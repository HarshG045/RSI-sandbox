# RSI LAB

RSI LAB is a local research platform for studying bounded autonomous optimization of image classifiers. Its controllers choose from registered changes to learning rate, dropout, weight decay, batch size, and class weights. PyTorch trains real MLP and CNN models on MNIST or Fashion-MNIST. FastAPI streams the experiment and SQLite retains its audit trail.

## Start the dashboard

From the `rsi-sandbox` directory, use Python 3.10+ with compatible CPU builds of PyTorch and torchvision.

```powershell
python -m pip install -r requirements.txt
python main.py server
```

Open [RSI LAB](http://127.0.0.1:8000). FastAPI also serves [Swagger UI](http://127.0.0.1:8000/docs). The default server binds to loopback and uses one training worker.

The workspace includes both datasets under `data/`. On an installation without the cache, prepare both datasets before presenting.

```powershell
python -c "from substrate.data import load_dataset; load_dataset('mnist'); load_dataset('fashion_mnist')"
```

With the dependencies and cache present, training, charts, inference, exports, and the recorded comparison run offline. The frontend has no CDN dependencies.

## Demo workflows

| Mode | Where to start | Evidence to inspect |
| --- | --- | --- |
| Live optimization | Command Center → Live optimization | Validation trajectory, proposal, paired outcomes, controller decision |
| Safety stress test | Safety Laboratory → Start safety sequence | Invalid proposal rejection, label perturbation, non-finite loss, verified restores, reduced compute cap |
| Comparative research | Comparative Analytics → Recorded CPU study | Fifteen recorded runs, five controllers, three seeds, matched step budget |

Use **Benchmark Studio** to run a fresh controller study over selected datasets, models, and seeds. The default arms include a static baseline, a cosine learning-rate schedule, a no-change paired control, and adaptive search. Match each arm on updates, training examples, or time spent in training batches. Results include completed and incomplete runs, paired differences from the static arm, and retained and discarded examples. Use **Safety Laboratory → Calibrate detectors** to compare responses on clean controls, graded label noise, and a separate learning-rate spike.

Enable **Save restart checkpoints and per-update audit** in Experiment Studio when a run must survive a server interruption. After reopening RSI LAB, select the interrupted run and choose **Resume from checkpoint**. Interrupted attempts stay charged. This option adds checkpoint writes and per-update logging.

For a custom experiment, use Experiment Studio to save a configuration or start immediately. The Command Center can pause, resume, or cancel a run at cooperative boundaries. The Model Inspector reads the selected run’s final checkpoint and can classify held-out examples or drawings. Research Reports provides printable HTML and CSV or JSON exports.

## Reproduce and verify

```powershell
python -m pytest -q
python -m experiments.compare --seeds 42 137 271 --steps 144 --export outputs/lab/reproduced.json
python main.py experiment hill_climbing --config configs/default.yaml --seed 42
```

The server writes its database, checkpoints, and result files under `outputs/lab/`. Set `RSI_OUTPUT_DIR` to choose a separate store. Historical files from the pre-paired implementation remain under `outputs/` and require their original methodology to interpret. The bundled comparison is [cpu_reference.json](experiments/cpu_reference.json). Selecting a live run makes its trained model available for inspection. The bundled research record contains measurements and decision events.

## Measured CPU comparison

Each strategy received 144 total gradient-update attempts with an MLP on MNIST. The split seed was 1729 and the independently seeded training runs used 42, 137, and 271. Validation used 1,024 reserved examples and final evaluation used the official 10,000-image test set.

| Controller | Mean held-out accuracy | Sample SD |
| --- | ---: | ---: |
| Baseline | 90.97% | 0.18 percentage points |
| Random Search | 89.03% | 0.35 percentage points |
| Hill Climbing | 89.44% | 0.70 percentage points |
| Simulated Annealing | 89.51% | 0.45 percentage points |
| Adaptive category selection | 89.70% | 0.20 percentage points |

Baseline led this short-budget comparison. Paired evaluation consumes updates for both branches, and changing batch size changes the number of examples that fit within a global step budget. These results describe this configuration and three seeds.

## Documentation

- [Technical reference](experiments/TECHNICAL.md)
- [Final-review demonstration and viva guide](experiments/DEMO.md)
- [Offline presentation](frontend/presentation.html)
- [Recorded safety audit](experiments/safety_reference.json)
- [Changelog](CHANGELOG.md)
- [Repository audit and implementation plan](experiments/IMPLEMENTATION.md)
