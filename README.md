# PINN Playground

**ECE 425/525 · Visual AI · Team P03**

Ziying Jia, Xingzhou Yu, and Anh Minh Nguyen

| Resource | Link |
| --- | --- |
| Live interactive website | [Open PINN Playground](https://jiaziying.github.io/pinn-playground/) |
| Five-minute presentation | [Watch the demo (4:58, Google Drive)](https://drive.google.com/file/d/1GuL7iTsxHjsM7GfmkStEYHB6KvKEkVUl/view?usp=sharing) |

## Overview

How much can a neural network learn about a moving wave from just a few height readings? In **Explore**, drop a ripple into a simulated pond and turn on the sensors to see what each one measures. **Learn** shows how a physics-informed neural network (PINN) uses the wave equation to check its predictions between measurements. **Experiment** tests that idea on a simplified two-dimensional wave whose exact height is known.

<img src="assets/v5-explore.png" alt="Explore screen with seven sensors on the pond, one selected height reading, and controls for wave speed and ripple strength." width="730">

*Explore with the sensors visible. Click a numbered sensor to read the wave height at that location.*

| Experiment | What you can try |
| --- | --- |
| [Learn with physics](https://jiaziying.github.io/pinn-playground/#experiment/physics) | Compare predictions with and without physics loss, vary its weight, and see what happens when the assumed wave speed is wrong. |
| [Represent a wave](https://jiaziying.github.io/pinn-playground/#experiment/representation) | Inspect five network architectures and compare how well they reproduce 1-cycle and 3-cycle ripples. |
| [Discover the wave speed](https://jiaziying.github.io/pinn-playground/#experiment/inverse) | Replay training to see how a PINN estimates an unknown wave speed from measured heights. |
| [Predict a new wave](https://jiaziying.github.io/pinn-playground/#experiment/operator) | Change the starting shape and compare DeepONet and learned convolution with the exact wave. |

## How much does the wave equation help?

1. Open [Learn with physics](https://jiaziying.github.io/pinn-playground/#experiment/physics) and choose **2 Change its weight**. All three networks saw the same 56 height readings. On 1,200 unseen points, relative height error falls from **28.8%** with physics off to **16.1%** at λ = 0.3, then rises to **18.6%** at λ = 2.
2. Select **Height error** and drag **Wave time**. The maps show one instant, while the table summarizes the entire test set. A model can do better overall and still miss the height at a particular point.
3. Choose **3 Test a wrong wave speed**. With λ fixed at 0.3, changing the assumed speed from 1.00 to 0.55 raises the error to **60.7%**. In this example, enforcing the wrong equation is worse than leaving the physics penalty off.

## Repository layout

| Path | Contents |
| --- | --- |
| [`web/`](web/) | Browser interface, JavaScript inference, and exported model weights |
| [`train_models.py`](train_models.py), [`train_wrong_rule.py`](train_wrong_rule.py), [`tools/train_*.py`](tools/) | Offline PyTorch and NumPy training and export scripts |
| [`checkpoints/`](checkpoints/), [`architecture_runs/`](architecture_runs/), [`representation_runs/`](representation_runs/), [`inverse_runs/`](inverse_runs/), [`operator_runs/`](operator_runs/) | Saved checkpoints, reference data, and evaluation results |

GitHub Pages serves the [interactive website](https://jiaziying.github.io/pinn-playground/). The browser evaluates the exported models locally. You can explore all four experiments without installing PyTorch or retraining the models.

## Run the website locally

The website uses HTML, CSS, JavaScript and saved model weights. Git, Python 3 and a web browser are sufficient. Python serves the files using its standard library.

1. Install [Git](https://git-scm.com/downloads) and [Python 3](https://www.python.org/downloads/) if needed. From a terminal, check that both are available.

   ```sh
   git --version
   python3 --version
   ```

2. Clone the public repository, then enter the project directory.

   ```sh
   git clone https://github.com/jiaziying/PINN-Playground.git
   cd PINN-Playground
   ```

3. Start the local server from that directory.

   ```sh
   python3 -m http.server 8000 --bind 127.0.0.1 --directory web
   ```

4. Open [the local website](http://127.0.0.1:8000/) and click **Add a ripple** in Explore. Keep the terminal open while using the site. Press **Ctrl+C** to stop the server.

<details>
<summary>Optional · Check the models, build an offline copy or reproduce training</summary>

From the repository root, run the numerical and asset checks with [Node.js](https://nodejs.org/). These scripts use built-in modules and were tested with Node.js 24.22.3.

```sh
node checks.mjs
node tools/check_architectures.mjs
node tools/check_wave_models.mjs
```

To build a self-contained copy that opens directly in a browser, run the command below and open `preview.html`.

```sh
python3 tools/make-review.py --experiment preview.html
```

For model training, use Python 3.12 and the versions below. This combination reproduced all nine archived architecture checkpoints on macOS. Run these commands from the repository root on macOS or Linux.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-training.txt "torch==2.4.1" "numpy==1.26.4"
python tools/verify_architecture_checkpoints.py
```

To retrain the experiments on CPU, run the scripts in this order. They write checkpoints, results and browser model files into the working copy. The representation experiment reuses the smooth-wave checkpoints from the first script.

```sh
python tools/train_architectures.py
python tools/train_representation_lab.py
python tools/train_inverse_lab.py
python tools/train_operator_lab.py
```

The saved results are in `architecture_runs/`, `representation_runs/`, `inverse_runs/` and `operator_runs/`. The original physics-loss experiments are in `train_models.py`, `train_wrong_rule.py` and `checkpoints/`. [Architecture experiment notes](docs/architecture-experiment.md)

</details>

## Team and acknowledgments

Ziying Jia developed, trained, and evaluated the wave models. Xingzhou Yu developed the web interface and integrated the visualizations. Anh Minh Nguyen coordinated the team review and edited the video. All three contributed to browser inference and the report.

The team generated the wave data from analytical solutions of the two-dimensional wave equation and trained the model weights used on the site. We used [PyTorch](https://pytorch.org/) for training and automatic differentiation and [NumPy](https://numpy.org/) for numerical calculations.

The physics loss follows the PINN formulation of [Raissi, Perdikaris and Karniadakis](https://maziarraissi.github.io/PINNs/). The architecture comparisons draw on [Fourier features](https://bmild.github.io/fourfeat/), [SIREN](https://www.vincentsitzmann.com/siren/), the [modified MLP](https://doi.org/10.1137/20M1318043) and [Gaussian radial basis networks](https://doi.org/10.1162/neco.1989.1.2.281). The new-wave experiment uses the [DeepONet branch-and-trunk architecture](https://arxiv.org/abs/1910.03193).
