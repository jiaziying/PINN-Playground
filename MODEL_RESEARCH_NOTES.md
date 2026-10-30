# Research notes: neural network architectures for 2D-wave PINNs

The web app v4 still contains only 3 real **Tanh MLP** PyTorch checkpoints, with fixed architecture `[3,48,48,48,1]`. **None of the architectures below have been trained or integrated in v4.**

## Existing research and code

- **NVIDIA PhysicsNeMo Sym: 2D Seismic Wave Propagation** — a coordinate-based time-dependent 2D acoustic wave PINN with fully connected networks; a second model can represent spatially varying velocity. Source: https://docs.nvidia.com/physicsnemo/25.08/physicsnemo-sym/user_guide/foundational/2d_wave_equation.html (legacy guide). Example source file `examples/seismic_wave/wave_2d.py`. The reference simulation is Devito FDM; no compatible pretrained checkpoint was confirmed in this review.
- **PINA: Applying Hard Constraints in PINNs to solve the Wave Problem** — explicit 2D time-dependent wave tutorial. Implements a custom PyTorch MLP with a zero boundary output transform `x(1-x)y(1-y) * NN(x,y,t)`. Source: https://pina-org.github.io/PINA/tutorial3/tutorial.html. Note the published example's problem definition emphasizes initial displacement and boundary constraints; check whether initial velocity is constrained before using it as a physically complete wave initial-value model.
- **SIREN** (Sitzmann et al., NeurIPS 2020) — periodic sine activations with specialized initialization for wavefields and their derivatives. Paper: https://proceedings.nips.cc/paper_files/paper/2020/hash/53c04118df112c13a8c34b38343b9c10-Abstract.html ; official implementation: https://github.com/vsitzmann/siren. The official repository has implementation/examples; a plug-compatible checkpoint for the particular current 2D standing-wave experiment was not verified.
- **Fourier feature / Modified Fourier MLP** — Fourier positional input encoding and gated modified MLP can help with frequency-rich solutions and spectral bias. Architecture documentation: https://docs.nvidia.com/physicsnemo/25.11/physicsnemo-sym/user_guide/theory/architectures.html ; research code: https://github.com/PredictiveIntelligenceLab/jaxpi (Flax/JAX, different framework). No exact compatible 2D wave weight was confirmed.
- **Spline-PINN** (Wandel et al., AAAI 2022) — physics-informed Hermite-spline CNN trained on damped wave equation, explicitly different from coordinate-based pointwise PINNs. Paper: https://ojs.aaai.org/index.php/AAAI/article/view/20830 ; official repo: https://github.com/vc-bonn/Spline_PINN ; authors' README links an external pretrained-model `Logger.zip` at https://cg.cs.uni-bonn.de/backend/v1/files/code/Spline_PINN/Logger.zip. This is promising to study if user interaction across conditions is a goal, but adapting it to current PINN MLP charts is a separate backend integration, not a drop-in weight swap.
- **PirateNet** — deeper residual adaptive PINN network (Wang et al., JMLR 2024); code in https://github.com/PredictiveIntelligenceLab/jaxpi ; a larger project than necessary for first architecture ablation.

## Recommended next small training comparison

1. Keep the current Tanh MLP as a baseline; first verify that the baseline itself is sufficiently converged and repeated-seed stable.
2. Add a **Fourier-feature MLP**, with the same coordinate inputs, scalar output and exactly the same 2D PDE/IC/BC and loss computation. Fourier features are a simple architectural difference, not a fundamentally new PINN training framework.
3. Optionally train **SIREN** as a second architecture ablation with its correct sine initialization; do not simply swap tanh for sin without adjusting the initialization and frequency scale.
4. For fair experiments, fix domain, reference solution, observed samples, collocation samples, split, training budgets, and compare parameter count or wall-clock time (not just step count), including repeated seeds if feasible.
5. Record relative L2 error against the same reference, BC/IC error, physics residual RMS, convergence curves, training cost and inference latency. Do not use training loss across different physics weights alone as a universal ranking.
6. If compute is limited, use saved checkpoints for website inference; updating sliders should select a genuinely trained model, not change a frozen model's training outcome.

## Important modeling distinction

PINN is a physics-informed **training approach**, not a single architecture. A U-Net/FNO trained only with supervised data is not a classical PINN. Applying a physics residual during training produces a different model and, in the operator case, possibly a PINO or physics-informed neural operator: do not conflate these names.
