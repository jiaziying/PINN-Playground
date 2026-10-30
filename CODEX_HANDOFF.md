# PINN Playground — v5 handoff

Project scope: interactive educational explainer for general **physics-informed neural networks**, titled **PINN Playground**. Do not put a physical-process name in the project title. Preserve three top-level tabs: Explore / Learn / Experiment.

Changes since v4, adapted from the teammate's **LATEST** `Flow & Learning` site only:
1. Explore adds a sparse-sensor story and numerical probe interaction without changing the water renderer.
2. Learn stays general, and now reinforces the difference between labeled data and unlabeled collocation points with a concept check.
3. Experiment includes an actual saved training-log inspector (scalar logs only) and a new wrong-physics training counterexample with a fourth PyTorch checkpoint.

Actual code: `web/app.js`, `web/index.html`, `web/styles.css`, `web/model_data.js` (original three models), `web/wrong_model_data.js` (additional model), `train_models.py`, `train_wrong_rule.py`.

Do not conflate these types of interaction:
- Explore: finite-difference simulation.
- Learn: generic explanatory computations / animations.
- Experiment: browser evaluation of real PyTorch-trained weights and recorded losses.

The wrong-physics run changes c from true 1.0 to assumed 0.55 **during training** with fixed lambda = 0.3, and the evaluation error/residual is computed against the true PDE. Never describe post-hoc residual reevaluation as retraining. The four models are single-seed prototype experiments; don't claim a general scientific conclusion.

For next tasks: extend carefully, retaining the useful teaching story, avoiding speculative 'planned' features in the UI, and keep initial-velocity objective details specific to Experiment rather than Learn. Front-end framework may change if necessary.
