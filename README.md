# PINN Playground — training curve navigation addition

Derived from the tested v5 NavigationSync version.

### Changes in this release
- Wrong Physics feedback now has a **View loss curves ↑** action alongside the previous **View updated results ↑**.
- The transient sync toast also links directly to the loss curves.
- Controlled Comparison has **See loss curves ↓**, and the training chart shows the selected checkpoint and return shortcuts.
- Jumping to loss curves highlights the existing training-history panel; a **Back to physics test ↓** action is available when opened from that test.
- The indicator explicitly clarifies that recorded training losses depend on the selected checkpoint, **not** on the evaluation-time slider.

### Preserved from v5 NavigationSync
All three tabs; numerical wave simulation; real PINN checkpoint data; network visualization; original checkpoint and time controls; reference, prediction and error heatmaps; original training-loss graph and step slider; physics comparison and evaluation metrics.

### Run
- `deploy/index.html` is a standalone HTML file.
- Or in `web`: `python -m http.server 8000`, open `http://localhost:8000`.

### Test
- Enter Experiment, scroll to Wrong Physics Experiment, click Incorrect assumption, then View loss curves ↑. The loss panel should be scrolled into view and highlighted. The selected-model indicator should match the experiment choice.
- At the training graph, use Back to physics test ↓, then View updated results ↑.
- Change the experiment time slider from 0.12 to 0.86. All three image heatmaps must still redraw, while the training curve remains a training-step history.
