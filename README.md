# jiaziying.github.io

## PINN Playground

**ECE 425/525 · Visual AI · Team P03**

Ziying Jia, Xingzhou Yu, and Anh Minh Nguyen

How much can a neural network learn about a moving wave from 56 height readings? PINN Playground lets you compare predictions with and without the wave equation, inspect the errors, and test what happens when the model assumes the wrong wave speed.

[Open the interactive website](https://jiaziying.github.io/pinn-playground/) · [Watch the demo (4:58, Google Drive)](https://drive.google.com/file/d/1GuL7iTsxHjsM7GfmkStEYHB6KvKEkVUl/view?usp=sharing) · [Read the setup guide and team credits](pinn-playground/README.md) · [Browse the source](pinn-playground/)

[![PINN Playground comparing wave predictions from three physics loss weights with the exact solution.](pinn-playground/docs/physics-weight.jpg)](https://jiaziying.github.io/pinn-playground/#experiment/physics)

### Run PINN Playground locally

Install [Git](https://git-scm.com/downloads) and [Python 3](https://www.python.org/downloads/), then run these commands in a terminal. The browser uses saved model weights, so there are no Python packages to install.

```sh
git clone https://github.com/jiaziying/jiaziying.github.io.git
cd jiaziying.github.io
python3 -m http.server 8000 --bind 127.0.0.1 --directory pinn-playground
```

Open [the local site](http://127.0.0.1:8000/) in a browser. Choose **Experiment → Learn with physics → 2 Change its weight** and move the time slider to compare the predictions. Press **Ctrl+C** in the terminal to stop the server.

### Team and acknowledgments

Ziying Jia trained and evaluated the models. Xingzhou Yu built the interface and integrated the visualizations. Anh Minh Nguyen coordinated the review and edited the video. All three contributed to browser inference and the report.

The experiments use simulated waves and analytical reference solutions. We used PyTorch and NumPy for offline modeling and JavaScript, Canvas, and WebGL for the interactive views. See the [project documentation](pinn-playground/README.md) for the methods, references, and a guided comparison.
