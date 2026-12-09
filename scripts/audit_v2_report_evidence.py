"""Check the submitted GPU archives and recompute the fixed-budget results."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np


POLICIES = ('random', 'confidence', 'output_deviation', 'verify_all')
REVISIONS = {'full': 'b3d33a744f1fa3ea400e5cc60c08c1d60ee9b4f7',
             'smoke': '1e3c8451e6a3fdcbce0a9932ea5ddaa64a261b7d'}


def digest(blob):
    return sha256(blob).hexdigest()


def verify_archive(path, profile, root):
    with ZipFile(path) as archive:
        members = {}
        for member in archive.infolist():
            name = member.filename.replace(chr(92), '/')
            if name.endswith('/'):
                continue
            key = name.split('/', 1)[1]
            if key in members:
                raise ValueError(f'Duplicate archive entry: {key}')
            members[key] = archive.read(member)
    manifest = json.loads(members['run.json'])
    if (manifest['profile'], manifest['device'], manifest['commit']) != (
        profile, 'cuda', REVISIONS[profile],
    ):
        raise ValueError(f'Unexpected provenance in {path.name}')
    expected = {'tests', 'runtime-matched', 'float16', 'bfloat16'}
    if profile == 'full':
        expected.update(('legacy-primary', 'legacy-rigorous'))
    if set(manifest['commands']) != expected:
        raise ValueError(f'Unexpected stage set in {path.name}')
    prefixes = {}
    checked = 0
    for stage in manifest['commands']:
        marker = json.loads(members[f'{stage}/completed.json'])
        prefix = f'{stage}/{marker["attempt"]}/'
        for name, value in marker['files'].items():
            if digest(members[prefix + name]) != value:
                raise ValueError(f'Artifact digest mismatch: {prefix + name}')
            checked += 1
        prefixes[stage] = prefix
    for name, value in manifest['code_sha256'].items():
        blob = subprocess.check_output(
            ['git', 'show', f'{manifest["commit"]}:{name}'], cwd=root,
        )
        windows = blob.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        if value not in (digest(blob), digest(windows)):
            raise ValueError(f'Source digest mismatch: {name}')
    test_log = members[prefixes['tests'] + 'run.log'].decode()
    if '116 passed' not in test_log:
        raise ValueError('Expected 116 passing tests')
    evidence = {
        'archive_sha256': digest(path.read_bytes()), 'commit': manifest['commit'],
        'gpu': manifest['gpu'], 'cuda': manifest['cuda'], 'tests_passed': 116,
        'source_hashes_checked': len(manifest['code_sha256']),
        'artifact_hashes_checked': checked,
        'stages': {stage: prefix.split('/')[1] for stage, prefix in prefixes.items()},
    }
    return evidence, members, prefixes


def analyze_model(blob, official):
    rows = list(csv.DictReader(io.StringIO(blob.decode())))
    groups = {}
    inputs = set()
    for row in rows:
        groups.setdefault(row['window_id'], []).append(row)
        inputs.add(row['sample_id'])
    if len(rows) != 2112 or len(inputs) != 264 or len(groups) != 66:
        raise ValueError('Unexpected campaign dimensions')
    totals = []
    for window in groups.values():
        if len(window) != 32:
            raise ValueError('Unexpected window size')
        counts = [sum(row[f'{policy}_replayed'] == 'True' for row in window)
                  for policy in POLICIES]
        if counts != [16, 16, 16, 32]:
            raise ValueError('Replay budgets differ from the recorded protocol')
        totals.append([
            sum(float(row['weight']) * int(row['harm']) for row in window),
            *[sum(float(row['weight']) * int(row[f'{policy}_output_harm']) for row in window)
              for policy in POLICIES],
        ])
    totals = np.asarray(totals)
    denominator = totals[:, 0].sum()
    estimates = totals[:, 1:].sum(axis=0) / denominator
    rng = np.random.default_rng(1213)
    sampled = totals[rng.integers(len(totals), size=(5000, len(totals)))].sum(axis=1)
    sampled = sampled[sampled[:, 0] > 0]
    paired = (sampled[:, 3, None] - sampled[:, 1:3]) / sampled[:, :1]
    results = {}
    for policy, estimate in zip(POLICIES, estimates):
        summary = official['policies'][policy]
        missed = sum(int(row[f'{policy}_output_harm']) for row in rows)
        if not np.isclose(summary['residual_harm'], estimate) or missed != summary['missed_harms']:
            raise ValueError(f'Published result differs from the records for {policy}')
        results[policy] = {
            'weighted_residual_harm': float(estimate), 'missed_harms': missed,
            'mean_instrumented_pipeline_ms': summary['instrumented_total_mean_ms_per_candidate'],
        }
    return {
        'inputs': len(inputs), 'injections': len(rows), 'windows': len(groups),
        'observed_harms': sum(int(row['harm']) for row in rows), 'policies': results,
        'exploratory_paired_output_deviation_minus_baseline': {
            policy: {
                'difference': float(estimates[2] - estimates[i]),
                'percentile_95': np.quantile(paired[:, i], [.025, .975]).tolist(),
                'valid_window_resamples': len(sampled),
            } for i, policy in enumerate(POLICIES[:2])
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', type=Path, required=True)
    p.add_argument('--smoke', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    full, records, prefixes = verify_archive(args.full, 'full', root)
    smoke, _, _ = verify_archive(args.smoke, 'smoke', root)
    base = prefixes['runtime-matched'] + 'results/'
    official = json.loads(records[base + 'summary.json'])
    models = {}
    for model in ('resnet18', 'mobilenet_v3_small'):
        blob = records[base + model + '.csv']
        if digest(blob) != official['models'][model]['records_sha256']:
            raise ValueError(f'Campaign record digest mismatch for {model}')
        models[model] = analyze_model(blob, official['models'][model])
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump({'full': full, 'smoke': smoke, 'matched_budget': models}, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
