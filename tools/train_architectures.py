"""Train and export the controlled, three-architecture 2-D wave experiment.

From the repository root: python tools/train_architectures.py
For an independent rerun: python tools/train_architectures.py --output-root /tmp/pinn-rerun
The original checkpoints and web/model_data.js are read-independent and untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_models as original

STEPS, WIDTH, PHYSICS_WEIGHT = 1250, 48, 0.3
INIT_SEEDS = (52, 53, 54)
PILOT_SEED, PILOT_STEPS = 71, 400
FOURIER_SEED, VALIDATION_SEED, TEST_SEED = 4171, 1049, 819
SNAPSHOT_STEPS = (1, 251, 626, 1001)
LABELS = {'tanh': 'Tanh MLP', 'fourier': 'Fourier-feature MLP', 'siren': 'SIREN'}
# Candidate grids and validation criterion are defined before training.
PILOT_OPTIONS = {
    'fourier': [{'scale': s, 'learningRate': 0.003} for s in (0.35, 0.70)],
    'siren': [{'omegaFirst': o, 'omegaHidden': 1.0, 'learningRate': lr}
              for o, lr in ((5.0, 0.001), (5.0, 0.003), (10.0, 0.001), (10.0, 0.003))],
}
FIXTURE_COORDINATES = [
    (0.76, 0.50, 0.50), (0.18, 0.21, 0.72), (0.44, 0.81, 0.39),
    (0.00, 0.50, 0.25), (1.00, 0.37, 0.89), (0.73, 0.0, 0.39),
    (0.59, 0.84, 1.0), (0.67, 0.63, 0.07), (0.04, 0.01, 0.99),
    (0.98, 0.99, 0.03), (0.33, 0.75, 0.25), (0.82, 0.44, 0.56),
]


def generator(seed):
    return torch.Generator(device='cpu').manual_seed(seed)


class WaveNet(nn.Module):
    def __init__(self, kind, cfg):
        super().__init__()
        self.kind = kind
        self.cfg = cfg
        inputs = 3
        if kind == 'fourier':
            frequencies = torch.randn(4, 3, generator=generator(FOURIER_SEED)) * cfg['scale']
            self.register_buffer('frequencies', frequencies)
            inputs += 8
        dimensions = [inputs, WIDTH, WIDTH, WIDTH, 1]
        self.layers = nn.ModuleList([nn.Linear(n, m) for n, m in zip(dimensions, dimensions[1:])])
        if kind == 'siren':
            self.omegas = [cfg['omegaFirst'], cfg['omegaHidden'], cfg['omegaHidden'], 1.0]
            # SIREN first-layer and hidden-layer weight ranges. Linear output
            # uses the preceding hidden frequency. Biases retain nn.Linear init.
            with torch.no_grad():
                for index, layer in enumerate(self.layers):
                    omega = self.omegas[min(index, 2)]
                    bound = 1.0 / layer.in_features if index == 0 else math.sqrt(6 / layer.in_features) / omega
                    layer.weight.uniform_(-bound, bound)
        else:
            self.omegas = [1.0] * 4

    def input_features(self, coordinates):
        if self.kind != 'fourier':
            return coordinates
        angles = 2 * math.pi * (coordinates @ self.frequencies.T)
        return torch.cat((coordinates, angles.sin(), angles.cos()), dim=-1)

    def layer_output(self, layer, index, values):
        values = layer(values)
        if index == len(self.layers) - 1:
            return values
        if self.kind == 'siren':
            return torch.sin(self.omegas[index] * values)
        return values.tanh()

    def forward(self, coordinates):
        values = self.input_features(coordinates)
        for i, layer in enumerate(self.layers):
            values = self.layer_output(layer, i, values)
        return values


def build_protocol_data():
    # Original samples() sets the global CPU RNG to seed 2026. Drawing
    # collocation points immediately afterwards reproduces its original order.
    obs, target, ic, bc, vi = original.samples()
    collocation = torch.stack([torch.rand(112, 3) for _ in range(STEPS)])
    held = generator(TEST_SEED)
    test_z = torch.rand(1200, 3, generator=held)
    probes = torch.rand(180, 3, generator=held)
    val = generator(VALIDATION_SEED)
    validation_z = torch.rand(1000, 3, generator=val)
    check = generator(2881)
    check_ic = torch.rand(256, 3, generator=check)
    check_ic[:, 0] = 0
    check_bc = torch.rand(256, 3, generator=check)
    for edge, points in enumerate(check_bc.chunk(4)):
        points[:, 1 if edge < 2 else 2] = edge % 2
    return {'obs': obs, 'target': target, 'initial': ic, 'boundary': bc, 'velocity': vi,
            'collocation': collocation, 'test': test_z, 'residualProbes': probes,
            'validation': validation_z, 'checkInitial': check_ic, 'checkBoundary': check_bc}


def train(kind, cfg, seed, steps, data, snapshot_dir=None):
    torch.manual_seed(seed)
    model = WaveNet(kind, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learningRate'])
    initial_target = original.exact(data['initial'])
    history = []
    seconds = 0.0
    snapshots = {}
    for step in range(1, steps + 1):
        tic = time.perf_counter()
        optimizer.zero_grad()
        observed = (model(data['obs']) - data['target']).square().mean()
        initial = (model(data['initial']) - initial_target).square().mean()
        boundary = model(data['boundary']).square().mean()
        points = data['velocity'].detach().clone().requires_grad_(True)
        value = model(points)
        derivative = torch.autograd.grad(value, points, torch.ones_like(value), create_graph=True)[0][:, 0:1]
        velocity = derivative.square().mean()
        physics = original.physics_residual(model, data['collocation'][step-1]).square().mean()
        total = 4*observed + 2*initial + 1.5*boundary + .22*velocity + PHYSICS_WEIGHT*physics
        total.backward()
        optimizer.step()
        if (step-1) % 25 == 0 or step == steps:
            history.append([step, *[float(x.detach()) for x in (total, observed, physics)]])
        seconds += time.perf_counter() - tic
        if snapshot_dir is not None and step in SNAPSHOT_STEPS:
            snapshots[step] = {key: val.detach().clone() for key, val in model.state_dict().items()}
    if snapshot_dir is not None:
        torch.save({'architecture':kind, 'config':cfg, 'seed':seed, 'statesAfterUpdate':snapshots},
                   snapshot_dir/f'{kind}-seed{seed}-intermediate.pt')
    return model.eval(), history, seconds


def relative_l2(prediction, target):
    return float(torch.linalg.vector_norm(prediction - target) / torch.linalg.vector_norm(target))


def pilots(data):
    configs = {'tanh': {'learningRate':0.003}}
    rows = []
    for kind, candidates in PILOT_OPTIONS.items():
        seen = []
        for cfg in candidates:
            model, _, seconds = train(kind, cfg, PILOT_SEED, PILOT_STEPS, data)
            with torch.no_grad():
                error = relative_l2(model(data['validation']), original.exact(data['validation']))
            seen.append((error, cfg))
            rows.append({'architecture':kind, 'seed':PILOT_SEED, 'steps':PILOT_STEPS,
                         **cfg, 'validationRelativeL2':error, 'trainSeconds':seconds})
        configs[kind] = min(seen, key=lambda pair: pair[0])[1]
    for row in rows:
        row['selected'] = all(row[k] == v for k, v in configs[row['architecture']].items())
    return configs, rows


def mode_trace(model):
    # Composite trapezoid quadrature for the continuum L2 spatial projection.
    with torch.no_grad():
        axis = torch.linspace(0, 1, 25)
        x, y = torch.meshgrid(axis, axis, indexing='ij')
        xy = torch.stack((x.flatten(), y.flatten()), dim=1)
        w = torch.ones(25, dtype=torch.float64)
        w[0] = w[-1] = 0.5
        w2 = torch.outer(w, w).flatten()
        basis = [((k*math.pi*xy[:, 0].double()).sin() * (math.pi*xy[:, 1].double()).sin())
                 for k in (1, 2)]
        projection = torch.stack([w2 * phi / (w2*phi.square()).sum() for phi in basis])
        rows = []
        for frame in range(41):
            t = frame/40
            z = torch.cat((torch.full((len(xy), 1), t), xy), dim=1)
            coefficients = projection @ model(z).flatten().double()
            rows.append({'t':t, 'reference1':0.76*math.cos(math.pi*math.sqrt(2)*t),
                        'reference2':0.24*math.cos(math.pi*math.sqrt(5)*t),
                        'predicted1':float(coefficients[0]), 'predicted2':float(coefficients[1])})
    return rows


def metrics_and_modes(model, data):
    trace = mode_trace(model)
    with torch.no_grad():
        z = data['test']
        pred, target = model(z), original.exact(z)
        early = z[:, 0] < 0.67
        metrics = {'relativeL2':relative_l2(pred, target),
                   'earlyL2':relative_l2(pred[early], target[early]),
                   'lateL2':relative_l2(pred[~early], target[~early]),
                   'initialMSE':float((model(data['checkInitial'])-original.exact(data['checkInitial'])).square().mean()),
                   'boundaryMSE':float(model(data['checkBoundary']).square().mean())}
    metrics['residualRms'] = float(original.physics_residual(model, data['residualProbes']).detach().square().mean().sqrt())
    for k in (1, 2):
        metrics[f'mode{k}MAE'] = statistics.mean(abs(row[f'predicted{k}']-row[f'reference{k}']) for row in trace)
    assert all(math.isfinite(value) for value in metrics.values())
    return metrics, trace


def parity_fixture(model):
    z = torch.tensor(FIXTURE_COORDINATES, dtype=torch.float32).requires_grad_(True)
    u = model(z)
    gradient = torch.autograd.grad(u.sum(), z, create_graph=True)[0]
    diagonals = [torch.autograd.grad(gradient[:,i].sum(), z, retain_graph=True)[0][:,i].detach()
                 for i in range(3)]
    fixture = []
    with torch.no_grad():
        reference = original.exact(z).flatten()
        activations = [model.input_features(z)]
        for idx, layer in enumerate(model.layers):
            activations.append(model.layer_output(layer, idx, activations[-1]))
        for i, (t,x,y) in enumerate(z.detach().tolist()):
            dtt, dxx, dyy = [float(col[i]) for col in diagonals]
            row = {'t':t,'x':x,'y':y,'prediction':float(u[i,0]),'dtt':dtt,'dxx':dxx,'dyy':dyy,
                   'residual':float(diagonals[0][i]-diagonals[1][i]-diagonals[2][i]),'reference':float(reference[i])}
            if i < 2:
                row['encoded'] = activations[0][i].tolist()
                row['hidden'] = [layer[i].tolist() for layer in activations[1:-1]]
            fixture.append(row)
    return fixture


def grid_fixture(model):
    axis = torch.linspace(0, 1, 43)
    probes = torch.arange(1, 12, 2) / 12
    x, y = torch.meshgrid(axis, axis, indexing='ij')
    px, py = torch.meshgrid(probes, probes, indexing='ij')
    rows = []
    for t in (0.17, 0.38, 0.76):
        grid = torch.stack((torch.full_like(x,t),x,y),dim=2).reshape(-1,3)
        points = torch.stack((torch.full_like(px,t),px,py),dim=2).reshape(-1,3)
        with torch.no_grad():
            relative = relative_l2(model(grid),original.exact(grid))
        rms = float(original.physics_residual(model,points).detach().square().mean().sqrt())
        rows.append({'t':t,'l2':relative,'rms':rms})
    return rows


def browser_record(model, cfg, history, metrics, trace):
    kind = model.kind
    encoding = {'type':'raw', 'includeRaw':True}
    if kind == 'fourier':
        encoding = {'type':'fourier','includeRaw':True,'matrix':model.frequencies.tolist()}
    layers = []
    for idx, layer in enumerate(model.layers):
        activation = 'linear' if idx == len(model.layers)-1 else ('sine' if kind == 'siren' else 'tanh')
        layers.append({'weights':layer.weight.detach().tolist(),'bias':layer.bias.detach().tolist(),
                       'activation':activation,'omega':model.omegas[idx]})
    return {'id':kind,'label':LABELS[kind], 'lambda':PHYSICS_WEIGHT,'assumedWaveSpeed':1,
            'inputEncoding':encoding,'layers':layers,'parameters':sum(p.numel() for p in model.parameters()),
            'history':history,'metrics':metrics,'modeTrace':trace,
            'training':{**cfg,'steps':STEPS,'seed':INIT_SEEDS[0]},'runs':[]}


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def run(out):
    torch.set_num_threads(2)
    random.seed(2026)
    data = build_protocol_data()
    runs_dir, web = out/'architecture_runs', out/'web'
    checkpoints = runs_dir/'checkpoints'
    checkpoints.mkdir(parents=True,exist_ok=True)
    web.mkdir(parents=True,exist_ok=True)
    torch.save(data,runs_dir/'shared_inputs.pt')
    configs, pilot_rows = pilots(data)
    write_csv(runs_dir/'pilots.csv',pilot_rows)
    print('Frozen settings:', configs, flush=True)
    export = {'version':1,'representativeSeed':INIT_SEEDS[0],'seeds':list(INIT_SEEDS),'models':{}}
    fixtures, grid_checks, rows, traces, summary = {}, {}, [], [], {}
    for kind, cfg in configs.items():
        group = []
        for seed in INIT_SEEDS:
            representative = seed == INIT_SEEDS[0]
            model, history, seconds = train(kind,cfg,seed,STEPS,data,checkpoints if representative else None)
            metrics, trace = metrics_and_modes(model,data)
            group.append({'seed':seed,'metrics':metrics,'trainSeconds':seconds})
            torch.save({'architecture':kind,'seed':seed,'config':cfg,'lambda_physics':PHYSICS_WEIGHT,'assumedWaveSpeed':1,
                        'state_dict':model.state_dict(),'steps':STEPS,'history':history,'metrics':metrics},checkpoints/f'{kind}-seed{seed}.pt')
            rows.append({'architecture':kind,'seed':seed,'parameters':sum(p.numel() for p in model.parameters()),
                         'steps':STEPS,'learningRate':cfg['learningRate'],'trainSeconds':seconds,**metrics})
            traces.extend({'architecture':kind,'seed':seed,**m} for m in trace)
            print(kind,seed,'relativeL2',round(metrics['relativeL2'],5),'RMS',round(metrics['residualRms'],5),'seconds',round(seconds,3),flush=True)
            if representative:
                fixtures[kind] = parity_fixture(model)
                grid_checks[kind] = grid_fixture(model)
                export['models'][kind] = browser_record(model,cfg,history,metrics,trace)
        export['models'][kind]['runs'] = group
        summary[kind] = {k:{'mean':statistics.mean(run['metrics'][k] for run in group),
                            'sampleSD':statistics.stdev(run['metrics'][k] for run in group)} for k in group[0]['metrics']}
    protocol = {
        'seeds':list(INIT_SEEDS),'representativeSeed':INIT_SEEDS[0], 'configurations':configs,
        'device':'cpu', 'threads':2, 'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,
        'machine':platform.machine(),'updates':STEPS,'optimizer':'Adam','dtype':'float32','width':WIDTH,
        'sharedData':{'dataSeed':2026,'observationCount':56,'observationTimeMaxExclusive':0.67,
                      'icCount':56,'bcCount':72,'ivCount':34,'collocationPerUpdate':112,
                      'collocationSchedule':'Same full sequence from the historical CPU generator state following samples().',
                      'evaluationSeed':TEST_SEED,'evaluationPointCount':1200,'residualProbeCount':180,
                      'earlyTestCount':int((data['test'][:,0]<0.67).sum()),'lateTestCount':int((data['test'][:,0]>=0.67).sum()),
                      'icAndBcEvaluationSeed':2881,'icCheckCount':256,'bcCheckCount':256},
        'lossWeights':{'observation':4,'initial':2,'boundary':1.5,'initialVelocity':0.22,'pde':PHYSICS_WEIGHT},
        'pilot':{'seed':PILOT_SEED,'steps':PILOT_STEPS,'validationSeed':VALIDATION_SEED,'validationPoints':1000,
                 'criterion':'Smallest final validation relative L2 among predefined candidate settings for each architecture.',
                 'candidates':PILOT_OPTIONS,'fourierMatrixSeed':FOURIER_SEED},
        'modeTrace':'L2 spatial projections at 41 evenly spaced times on a 25x25 trapezoidal grid; reference coefficients analytically evaluated.',
        'history':'Each logged loss was measured before the indexed update, matching train_models.py. Intermediate snapshots and the final state are captured after their indexed update.',
        'extraRepresentativeSnapshotSteps':list(SNAPSHOT_STEPS), 'fullSeedCheckpointStep':STEPS,
        'timing':'Training iteration wall clock excludes construction, validation, diagnostics, snapshots, and serialization.',
    }
    save_json(runs_dir/'protocol.json',protocol)
    save_json(runs_dir/'summary.json',summary)
    save_json(runs_dir/'parity.json',fixtures)
    save_json(runs_dir/'grid_parity.json',grid_checks)
    write_csv(runs_dir/'results.csv',rows)
    write_csv(runs_dir/'modal_traces.csv',traces)
    js = 'window.PINN_ARCHITECTURES = '+json.dumps(export,separators=(',',':'),allow_nan=False)+';\n'
    tmp = web/'architecture_models.js.tmp'
    tmp.write_text(js)
    tmp.replace(web/'architecture_models.js')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output-root',type=Path,default=ROOT)
    run(cli.parse_args().output_root.resolve())
