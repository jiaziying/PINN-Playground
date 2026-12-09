"""Fit and export the wave operators used in Experiment / Predict a new wave."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'operator_runs'
N, STEPS, SPEED = 25, 64, 1.0
MODES = [(1, 1), (2, 1), (1, 2), (3, 2)]
SEED = 1437
DT, DX = 1 / STEPS, 1 / (N - 1)
R2 = (SPEED * DT / DX) ** 2


def wave_basis():
    y, x = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N), indexing='ij')
    fields = np.array([np.sin(m * np.pi * x) * np.sin(n * np.pi * y) for m, n in MODES])
    fields[:, [0, -1], :] = 0
    fields[:, :, [0, -1]] = 0
    omega = np.array([np.pi * np.hypot(m, n) for m, n in MODES])
    times = np.linspace(0, 1, STEPS + 1)
    basis = fields[:, None] * np.cos(omega[:, None] * times)[..., None, None]
    tgrid, yy, xx = np.meshgrid(times, y[:, 0], x[0, :], indexing='ij')
    coords = np.stack([tgrid, xx, yy], axis=-1).reshape(-1, 3)
    return fields, basis, coords, omega


def stencil_parts(frames):
    """Untied radius-one/radius-two differences with odd reflection at zero walls."""
    parts = []
    for radius in (1, 2):
        out = np.zeros_like(frames)
        for axis in (-1, -2):
            for sign in (-1, 1):
                idx = np.arange(N) + radius * sign
                reflection = np.where((idx < 0) | (idx >= N), -1, 1)
                idx = np.where(idx < 0, -idx, np.where(idx >= N, 2 * (N - 1) - idx, idx))
                shape = [1] * frames.ndim
                shape[axis] = N
                out += np.take(frames, idx, axis=axis) * reflection.reshape(shape)
        out -= 4 * frames
        out[..., [0, -1], :] = 0
        out[..., :, [0, -1]] = 0
        parts.append(out)
    return parts


def fit_stepper(train, basis):
    # Consistency constrains the inner tap to 1 - 4*outer, and the center to -4*(inner+outer).
    xy = basis[:, 1:-1]
    near, far = stencil_parts(xy)
    design = R2 * (far - 4 * near)
    residual = basis[:, 2:] - 2 * xy + basis[:, :-2] - R2 * near
    gram = train.T @ train
    a, b = design.reshape(len(MODES), -1), residual.reshape(len(MODES), -1)
    numerator = np.sum((gram @ a) * b)
    denominator = np.sum((gram @ a) * a)
    return float(numerator / denominator)


def propagate(fields, outer):
    result = np.zeros((fields.shape[0], STEPS + 1, N, N))
    result[:, 0] = fields
    near, far = stencil_parts(fields)
    result[:, 1] = fields + .5 * R2 * ((1 - 4 * outer) * near + outer * far)
    for frame in range(1, STEPS):
        now = result[:, frame]
        near, far = stencil_parts(now)
        result[:, frame + 1] = 2 * now - result[:, frame - 1] + R2 * ((1 - 4 * outer) * near + outer * far)
    return result


class Operator(nn.Module):
    """Linear branch on all initial grid nodes; MLP trunk on (t,x,y)."""
    def __init__(self):
        super().__init__()
        self.branch = nn.Linear(N * N, 16, bias=False)
        self.trunk = nn.Sequential(nn.Linear(15, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 16))

    def coordinates(self, z):
        phase = math.pi * z
        features = torch.cat([2*z - 1, torch.sin(phase), torch.cos(phase), torch.sin(2*phase), torch.cos(2*phase)], dim=1)
        wall = torch.sin(phase[:, 1]) * torch.sin(phase[:, 2])
        wall = torch.where((z[:, 1:] == 0).any(dim=1) | (z[:, 1:] == 1).any(dim=1), 0, wall)
        return self.trunk(features) * wall[:, None]


def fit_deeponet(train, val, fields, basis, coords):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model = Operator()
    rng = np.random.default_rng(SEED + 1)
    fields_t = torch.tensor(fields.reshape(4, -1), dtype=torch.float32)
    train_t = torch.tensor(train, dtype=torch.float32)
    initial = train_t @ fields_t
    z = torch.tensor(coords, dtype=torch.float32)
    waves = torch.tensor(basis.reshape(4, -1), dtype=torch.float32)
    optim = torch.optim.Adam(model.parameters(), lr=.0018)
    eval_idx = torch.tensor(rng.choice(len(z), 1700, replace=False))
    val_t = torch.tensor(val, dtype=torch.float32)
    val_target = val_t @ waves[:, eval_idx]
    best, best_error, best_step, loss_log = None, float('inf'), 0, []
    for step in range(1, 2601):
        if step == 1601:
            optim.param_groups[0]['lr'] = .00065
        idx = torch.tensor(rng.integers(0, len(z), 320))
        cases = torch.tensor(rng.choice(len(train), 20, replace=False))
        pred = model.branch(initial[cases]) @ model.coordinates(z[idx]).T
        loss = (pred - train_t[cases] @ waves[:, idx]).square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        if step % 200 == 0:
            with torch.no_grad():
                val_est = model.branch(val_t @ fields_t) @ model.coordinates(z[eval_idx]).T
                val_error = torch.linalg.norm(val_est - val_target).item() / torch.linalg.norm(val_target).item()
            loss_log.append({'step':step, 'trainingBatchMSE':loss.item(), 'validationRelativeL2':val_error})
            if val_error < best_error:
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_error, best_step = val_error, step
    model.load_state_dict(best)
    with torch.no_grad():
        trunk = torch.cat([model.coordinates(chunk) for chunk in z.split(8192)])
        response = (model.branch(fields_t) @ trunk.T).numpy().reshape(basis.shape)
    return model, response, loss_log, best_step


def zero_crossing(trace):
    for i in range(1, len(trace)):
        if trace[i - 1] > 0 >= trace[i]:
            return (i - 1 + trace[i - 1] / (trace[i - 1] - trace[i])) * DT
    return None


def evaluate(unseen, waves, truth, fields):
    diff = (waves - truth).reshape(4, -1)
    truth_flat = truth.reshape(4, -1)
    eg, tg = diff @ diff.T, truth_flat @ truth_flat.T
    projection = np.einsum('ktyx,jyx->tkj', waves, fields, optimize=True) / np.sum(fields * fields, axis=(1, 2))
    reference_projection = np.einsum('ktyx,jyx->tkj', truth, fields, optimize=True) / np.sum(fields * fields, axis=(1, 2))
    per_case = []
    for a in unseen:
        mode = int(np.argmax(np.abs(a)))
        trace = (projection[:, :, mode] @ a) * np.sign(a[mode])
        target = (reference_projection[:, :, mode] @ a) * np.sign(a[mode])
        crossing, ref = zero_crossing(trace), zero_crossing(target)
        relative = np.sqrt(max(0, a @ eg @ a) / (a @ tg @ a))
        per_case.append({'relativeL2':float(relative), 'crossingLag':None if crossing is None else crossing - ref})
    lags = [abs(row['crossingLag']) for row in per_case if row['crossingLag'] is not None]
    return {'meanRelativeL2': np.mean([x['relativeL2'] for x in per_case]), 'meanAbsoluteCrossingLag':np.mean(lags) if lags else None, 'crossingCount':len(lags), 'cases':per_case}, projection


def as_numbers(value):
    return np.array(value, dtype=float).round(9).tolist()


def write_json(path, obj):
    path.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False) + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fields, truth, coords, omega = wave_basis()
    rng = np.random.default_rng(SEED)
    # Distinct full initial conditions; rounding lets each of them be reproduced in the control panel.
    coeffs = np.round(rng.uniform(-.45, .45, (112, 4)), 2)
    assert len(np.unique(coeffs, axis=0)) == len(coeffs)
    train, val, test = np.split(coeffs, [64, 80])
    outer = fit_stepper(train, truth)
    q = np.linspace(0, np.pi, 4097)
    symbol = 2 * ((1 - 4*outer) * (np.cos(q)-1) + outer * (np.cos(2*q)-1))
    assert symbol.max() < 1e-10 and -2 * R2 * symbol.min() <= 4
    model, deep, loss, step = fit_deeponet(train, val, fields, truth, coords)
    sets = {'fd':propagate(fields, 0), 'conv':propagate(fields, outer), 'deep':deep}
    assert all(np.isfinite(a).all() for a in sets.values())
    report, projections = {}, {}
    for tag, values in sets.items():
        report[tag], projection = evaluate(test, values, truth, fields)
        projections[tag] = as_numbers(projection)
    layers = [layer for layer in model.trunk if isinstance(layer, nn.Linear)]
    serialize = lambda p: as_numbers(p.detach().cpu().numpy())
    cases = [{'id':f'{tag}-{i+1:02d}', 'split':tag, 'a':a.tolist()} for tag, split in [('train', train), ('held-out', test)] for i, a in enumerate(split)]
    config = {'seed':SEED,'grid':N,'steps':STEPS,'dt':DT,'dx':DX,'c':SPEED,'modes':MODES,'trainingCount':len(train),'validationCount':len(val),'testCount':len(test),'deepSelectedStep':step,'trainedOuter':outer,'branchInputs':N*N,'latentSize':16}
    full = {'config':config,'methods':report,'lossLog':loss}
    write_json(OUT/'metrics.json', full)
    write_json(OUT/'splits.json', {'train':train.tolist(),'validation':val.tolist(),'test':test.tolist()})
    torch.save(model.state_dict(), OUT/'deeponet.pt')
    data = {'config':config,'cases':cases,'weights':{'branch':serialize(model.branch.weight),'trunk':[{'w':serialize(l.weight),'b':serialize(l.bias)} for l in layers]},'projection':projections,'summary':{k:{m:v for m,v in stats.items() if m != 'cases'} for k, stats in report.items()}}
    (ROOT/'web'/'operator_data.js').write_text('window.WAVE_OPERATOR_DATA='+json.dumps(data,separators=(',', ':'),allow_nan=False)+';\n')
    print(json.dumps({'config':config,'summary':data['summary']}, indent=2))


if __name__ == '__main__':
    main()
