# Reproduce the architecture experiment

This benchmark trains three coordinate networks on one two-mode standing wave. The final site uses these runs in **Experiment → Represent a wave** alongside the gated MLP and RBF runs in `representation_runs/`.

## Run the local site

Build the offline preview from the repository root. The preview includes the saved model weights.

```sh
python3 tools/make-review.py --architectures preview.html
```

The editable entry point is `web/index.html`. For a local HTTP server, run `python3 -m http.server 8000 --directory web` and open `http://localhost:8000/#experiment/representation`. The served index defaults to Explore without that fragment.

## Reproduce the numbers

This run used Apple M3 Pro CPU, two PyTorch threads, Python 3.8.20, PyTorch 2.4.1 and NumPy 1.24.4. The website runs independently of Python. The numerical run uses the project's existing PyTorch training functions.

```sh
python tools/train_architectures.py --output-root ../pinn-independent-run
python tools/verify_architecture_checkpoints.py --output-root ../pinn-independent-run
node checks.mjs
node tools/check_architectures.mjs
node tools/benchmark_architectures.mjs
```

On macOS, the optional Apple JavaScriptCore interpreter can run `tools/check_architectures_jsc.js` from the project root.

The Python commands train and verify an independent output directory. The Node commands check the files currently installed in this project. To regenerate the displayed architecture models from scratch, use the trainer with its default output root. For ordinary review, the saved weights are ready to use.

## Training and evaluation

All nine formal runs use a fixed wave speed of 1, a PDE weight of 0.3 and 1,250 Adam updates at a learning rate of 0.003. Initialization seeds are 52, 53 and 54. The site shows seed 52 and the aggregate of all three seeds. The Fourier model uses raw coordinates and four sine/cosine pairs generated with a fixed bandwidth of 0.35. SIREN uses a first-layer frequency of 5, hidden-layer frequency of 1 and sine-specific initialization. A separate seed (71) and validation set selected these settings.

Each run receives the same 56 labeled observations, 56 initial-displacement points, 72 boundary points, 34 initial-velocity points and sequence of 112 collocation points per step. The relative L2 comparison uses 1,200 common test points. The reported residual RMS uses 180 separately drawn space–time probes. The interactive time-slice diagnostics use a 43 × 43 spatial grid and 36 spatial residual probes at the selected time.

## Files

| Path | Contents |
|---|---|
| `web/architecture_models.js` | Three representative sets of weights, recorded losses, mode traces and aggregate inputs |
| `web/architecture_runtime.js` | Forward evaluations, hidden activations, exact-solution values, diagonal second derivatives and field slices |
| `web/architecture_lab.js`, `web/architecture_lab.css` | Paired model comparison and linked point inspector |
| `architecture_runs/protocol.json`, `pilots.csv` | Training settings, sample counts, separate validation results and selected configurations |
| `architecture_runs/results.csv`, `summary.json` | Individual test metrics and mean with sample standard deviation |
| `architecture_runs/modal_traces.csv` | Exact and learned amplitudes of both modes at 41 times for all nine runs |
| `architecture_runs/shared_inputs.pt` | Fixed training, validation and evaluation inputs |
| `architecture_runs/checkpoints/` | Nine final checkpoints and four intermediate states for each seed-52 model |
| `architecture_runs/parity.json`, `grid_parity.json` | Reference values from PyTorch used to test the JavaScript evaluator |
| `architecture_runs/js_parity.json`, `javascriptcore_parity.json`, `javascript_latency.json` | Numerical cross-checks and local JavaScript CPU timings. Timings exclude painting |

An independent rerun on the same Mac reproduced the nine scientific result rows, representative weights and histories, mode traces and numerical reference fixtures. Elapsed times vary. The original tanh checkpoints reflect their historical training environment. Use the newly trained tanh network for comparisons with Fourier and SIREN.
