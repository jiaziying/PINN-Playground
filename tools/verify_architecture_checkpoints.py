"""Check reproducibility of the final checkpoints, data, metrics and browser export."""
import argparse
import csv
import json
from pathlib import Path

import torch

import train_architectures as training


def verify(root):
    runs = root/'architecture_runs'
    data = torch.load(runs/'shared_inputs.pt', map_location='cpu', weights_only=True)
    expected_data = training.build_protocol_data()
    assert set(data) == set(expected_data)
    assert all(torch.equal(data[key], expected_data[key]) for key in data), 'Shared input mismatch'

    # Validate the modal diagnostic against the known solution, independently of weights.
    trace = training.mode_trace(training.original.exact)
    for k in (1, 2):
        assert max(abs(row['reference'+str(k)]-row['predicted'+str(k)]) for row in trace) < 1e-5

    source = (root/'web'/'architecture_models.js').read_text()
    expression = source.split('=',1)[1].strip()
    assert expression.endswith(';')
    payload = json.loads(expression[:-1])
    with (runs/'results.csv').open() as file:
        results = list(csv.DictReader(file))
    expected = {(kind,seed) for kind in training.LABELS for seed in training.INIT_SEEDS}
    assert {(row['architecture'],int(row['seed'])) for row in results} == expected and len(results) == len(expected)
    for row in results:
        kind, seed = row['architecture'], int(row['seed'])
        state = torch.load(runs/'checkpoints'/f'{kind}-seed{seed}.pt', map_location='cpu', weights_only=True)
        assert state['steps'] == training.STEPS and len(state['history']) == 51
        model = training.WaveNet(kind,state['config'])
        model.load_state_dict(state['state_dict'])
        metrics, trace = training.metrics_and_modes(model.eval(),data)
        for key, value in metrics.items():
            assert abs(value-float(row[key])) < 2e-6, (kind,seed,key,value,row[key])
        if seed == payload['representativeSeed']:
            exported = payload['models'][kind]
            rep = training.browser_record(model,state['config'],state['history'],metrics,trace)
            assert rep['layers'] == exported['layers'] and rep['inputEncoding'] == exported['inputEncoding']
            intermediate = torch.load(runs/'checkpoints'/f'{kind}-seed{seed}-intermediate.pt', map_location='cpu', weights_only=True)
            assert tuple(intermediate['statesAfterUpdate']) == training.SNAPSHOT_STEPS
            for checkpoint in intermediate['statesAfterUpdate'].values():
                model.load_state_dict(checkpoint)
                assert torch.isfinite(model(data['test'][:16])).all()
    print('Verified identical generated inputs, analytic modal projections, all nine checkpoints, metrics, and representative weight exports and snapshots.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,default=training.ROOT)
    verify(parser.parse_args().output_root.resolve())
