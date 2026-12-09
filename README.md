# PINN Playground

Explore simulates a lightly damped pond. Learn introduces physics-informed training. The first Experiment track simplifies the water surface to an undamped, two-dimensional standing wave with a known reference solution, so the wave height, its curvatures and the agreement between the two sides of the PDE can be checked separately.

## Open the site

[Open PINN Playground](https://jiaziying.github.io/pinn-playground/). The public site serves the contents of `web/` from the `pinn-playground/` directory of `jiaziying/jiaziying.github.io`.

Serve the editable site from the root of this project.

```sh
python3 -m http.server 8000 --directory web
```

Open http://localhost:8000/#experiment/physics to enter the lab, or http://localhost:8000/ to start at Explore. To create an offline HTML file with all model data, run the command below. The HTML opens directly in a browser and requires no server, network connection or Python installation to view.

```sh
python3 tools/make-review.py --experiment preview.html
```

## Experiments

| Route after `#experiment/` | Task | Saved results |
|---|---|---|
| `physics` | Follow three controlled comparisons on the same water surface. Add the wave-equation loss, vary its weight, then change the assumed wave speed. Each step has full-domain scores, synchronized maps and measurement-fit histories from the original runs. | `checkpoints/`, `web/model_data.js`, `web/wrong_model_data.js` |
| `representation` | Compare tanh, Fourier features, SIREN, a gated Modified MLP and an additive Gaussian RBF using identical observations and collocation points. Switch the secondary spatial mode from (2,1) to (6,1). | `architecture_runs/`, `representation_runs/` |
| `inverse` | Estimate the wave speed from height measurements. Replay how the estimate changes from its starting guess and compare it with the true speed. | `inverse_runs/` |
| `operator` | Blend two held-out starting shapes and compare DeepONet and learned convolution with the exact wave at two times. The error summary covers 32 held-out shapes. | `operator_runs/` |

The representation tab shows seed 52 on the maps. The test summary uses seeds 52, 53 and 54. Relative field error uses 1,200 held-out space-time points. Residual and curvature errors use 180 separate points. Training observations stop at t = 0.67 in the representation study. PDE collocation still covers the full time interval. The smooth-case training recipe stays fixed on the more oscillatory case.

The inverse experiment uses 56 spatially matched interior measurements in each window. Training learns a positive speed jointly with the field in the inverse condition. In the operator experiment all three methods receive the entire 25 × 25 initial displacement grid. Evaluation uses 32 unseen mixtures drawn from the same four-mode family used for training. Its scores describe generalization to new initial conditions and have a different meaning from single-solution reconstruction error.

## Reproduce the training

The site ships with the weights and results. For retraining, install the Python packages in `requirements-training.txt` in a virtual environment. All stages run on CPU. The commands operate on the corresponding run directory and web-data export in the working copy.

```sh
python tools/train_architectures.py
python tools/train_representation_lab.py
python tools/train_inverse_lab.py
python tools/train_operator_lab.py
```

The first command reproduces the original nine matched smooth-case checkpoints, which are reused by the second command. Run `python tools/train_representation_lab.py --evaluate-only` to regenerate the metrics and browser payload from existing checkpoints. Run `python tools/verify_architecture_checkpoints.py` for independent checkpoint evaluation. The archived mid-project training programs are `train_models.py` and `train_wrong_rule.py`.

## Check the site

```sh
node checks.mjs
node tools/check_architectures.mjs
node tools/check_wave_models.mjs
```

The checks cover original model fingerprints, local HTML assets and JavaScript predictions versus PyTorch. The final command checks both wave cases, all inverse replay grids, and entire held-out trajectories for the three operator methods.
