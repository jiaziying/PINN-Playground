"""Train matched fixed-speed and inverse wave PINNs and export their measured traces."""
import argparse
import base64
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train_models import exact, make_model, samples
from train_wrong_rule import physics_residual_assumed

WINDOWS = {"short": 0.20, "long": 0.67}
SEEDS = (52, 53, 54)
REGIMES = {"learned": None, "correct": 1.0, "wrong": 0.55}
STEPS = 2500
SNAPSHOTS = (0, 250, 750, 1500, STEPS)
TIMES = torch.linspace(0, 1, 101)
X = torch.linspace(0, 1, 51)
FRAME_TIMES = torch.linspace(0, 1, 21)


def inputs():
    obs, target, ic, bc, vi = samples()
    noise = target - exact(obs)
    collocation = torch.rand(STEPS, 112, 3)
    evaluation = torch.rand(1200, 3, generator=torch.Generator().manual_seed(819))
    return obs, noise, ic, bc, vi, collocation, evaluation


def make_observations(obs, noise, end):
    z = obs.clone()
    z[:, 0] *= end / 0.67
    return z, exact(z) + noise


def line_coordinates():
    t_grid, x_grid = torch.meshgrid(FRAME_TIMES, X, indexing="ij")
    line = torch.stack((t_grid, x_grid, torch.full_like(t_grid, 0.5)), dim=-1)
    probe = torch.stack((TIMES, torch.full_like(TIMES, 0.25), torch.full_like(TIMES, 0.5)), dim=1)
    return line, probe


def values(tensor):
    return tensor.detach().numpy().round(6).astype(float).round(6).tolist()


def held_error(pred, truth):
    return float(torch.linalg.vector_norm(pred - truth) / torch.linalg.vector_norm(truth))


def replay(model, speed, truth, test, line, probe):
    with torch.no_grad():
        prediction = model(test)
        late = test[:, 0] >= 0.67
        return {"c": float(speed.detach()), "error": held_error(prediction, truth),
                "lateError": held_error(prediction[late], truth[late]),
                "profile": values(model(line).squeeze(-1)),
                "trace": values(model(probe).squeeze(-1))}


def run(data, window, mode, seed, checkpoints):
    obs, noise, ic, bc, vi, collocation, test = data
    z, target = make_observations(obs, noise, WINDOWS[window])
    initial, truth = exact(ic), exact(test)
    line, probe = line_coordinates()
    torch.manual_seed(seed)
    model = make_model()
    fixed = REGIMES[mode]
    log_c = torch.tensor(math.log(0.55 if fixed is None else fixed), requires_grad=fixed is None)
    params = list(model.parameters()) + ([log_c] if fixed is None else [])
    optimizer = torch.optim.Adam(params, lr=0.003)
    history, frames, states = [], {}, {}
    for step in range(STEPS + 1):
        if step > 0:
            velocity_points = vi.detach().requires_grad_(True)
            v = torch.autograd.grad(model(velocity_points).sum(), velocity_points, create_graph=True)[0][:, :1]
            residual = physics_residual_assumed(model, collocation[step - 1], log_c.exp())
            loss = (4 * (model(z) - target).square().mean() + 2 * (model(ic) - initial).square().mean()
                    + 1.5 * model(bc).square().mean() + 0.22 * v.square().mean()
                    + 0.3 * residual.square().mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        speed = log_c.detach().exp()
        if step % 25 == 0:
            history.append(round(float(speed), 7))
        if seed == SEEDS[0] and step in SNAPSHOTS:
            frames[str(step)] = replay(model, speed, truth, test, line, probe)
            states[step] = {"model": {k: v.detach().clone() for k, v in model.state_dict().items()}, "logC": float(log_c.detach())}
    with torch.no_grad():
        pred = model(test)
        late = test[:, 0] >= 0.67
        stats = {"window": window, "model": mode, "seed": seed, "speed": float(speed),
                 "relativeL2": held_error(pred, truth), "lateL2": held_error(pred[late], truth[late])}
    if seed == SEEDS[0]:
        torch.save({"states": states, "seed": seed, "regime": mode, "window": window}, checkpoints / f"{window}-{mode}.pt")
    return stats, {"speedHistory": history, "frames": frames}


def export_fields(out, bundle):
    # time -> y increasing -> x increasing; quantization error is at most 5e-5.
    axis = torch.linspace(0, 1, 25)
    t, y, x = torch.meshgrid(FRAME_TIMES, axis, axis, indexing="ij")
    coordinates = torch.stack([t, x, y], dim=-1).reshape(-1, 3)

    def quantize(values):
        scaled = np.rint(values.detach().numpy().flatten().astype(np.float64) * 10000)
        if not np.isfinite(scaled).all() or np.abs(scaled).max() > 32767:
            raise ValueError("Wave values outside the quantization range")
        return base64.b64encode(scaled.astype("<i2").tobytes()).decode("ascii")

    field = {"size": len(axis), "scale": 10000, "frames": len(FRAME_TIMES),
             "reference": quantize(exact(coordinates)), "runs": {}}
    with torch.no_grad():
        for window in WINDOWS:
            field["runs"][window] = {}
            for mode in REGIMES:
                saved = torch.load(str(out / "inverse_runs" / "checkpoints" / f"{window}-{mode}.pt"),
                                   map_location="cpu", weights_only=True)["states"]
                snapshots = {}
                for step in SNAPSHOTS:
                    model = make_model()
                    model.load_state_dict(saved[step]["model"])
                    snapshots[str(step)] = quantize(model.eval()(coordinates))
                field["runs"][window][mode] = snapshots
    bundle["fields"] = field
    (out / "web" / "inverse_models.js").write_text("window.PINN_INVERSE = " + json.dumps(bundle, separators=(",", ":"), allow_nan=False) + ";\n")


def main(out):
    checkpoints = out / "inverse_runs" / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    (out / "web").mkdir(parents=True, exist_ok=True)
    data = inputs()
    line, probe = line_coordinates()
    meta = {"windows": WINDOWS, "seeds": SEEDS, "displaySeed": SEEDS[0], "steps": STEPS,
            "snapshotSteps": SNAPSHOTS, "historyEvery": 25, "observations": 56, "initialHeight": 56,
            "initialVelocity": 34, "boundary": 72, "collocationPerStep": 112, "testPoints": 1200,
            "lateStarts": 0.67, "physicsWeight": 0.3, "speedStart": 0.55,
            "network": "tanh 3–48–48–48–1", "lr": 0.003,
            "speedParameterization": "exp(log_c)", "probe": [0.25, 0.5]}
    bundle = {"meta": meta, "times": values(TIMES), "x": values(X), "frameTimes": values(FRAME_TIMES),
              "referenceProfile": values(exact(line.reshape(-1, 3)).reshape(len(FRAME_TIMES), -1)),
              "referenceTrace": values(exact(probe).flatten()), "runs": {}}
    rows = []
    for window in WINDOWS:
        bundle["runs"][window] = {}
        for mode in REGIMES:
            group = []
            for seed in SEEDS:
                stats, trace = run(data, window, mode, seed, checkpoints)
                rows.append(stats)
                group.append(stats)
                if seed == SEEDS[0]:
                    bundle["runs"][window][mode] = trace
                print(json.dumps(stats), flush=True)
            bundle["runs"][window][mode]["summary"] = {
                key: {"mean": statistics.mean(r[key] for r in group), "sd": statistics.stdev(r[key] for r in group)}
                for key in ("speed", "relativeL2", "lateL2")}
    (out / "inverse_runs" / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (out / "inverse_runs" / "results.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    export_fields(out, bundle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--export-fields-only", action="store_true", help="Rebuild the 2-D replay from previously trained checkpoints.")
    args = parser.parse_args()
    if args.export_fields_only:
        file = args.output_root / "web" / "inverse_models.js"
        bundle = json.loads(file.read_text().split(" = ", 1)[1].strip()[:-1])
        export_fields(args.output_root, bundle)
    else:
        main(args.output_root)
