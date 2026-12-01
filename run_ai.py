"""Reproduce molecular target screening, its benchmark, chemical backgrounds and target ranks."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=root / 'inputs')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default=None)
    parser.add_argument('--batch', type=int, default=80)
    args = parser.parse_args()
    inputs, out = args.inputs.resolve(), args.out.resolve()
    if args.batch < 1 or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error('Choose a positive batch size and an empty output directory.')
    for line in (root / 'DATA_SHA256SUMS').read_text().splitlines():
        relative = Path(line.split('  ', 1)[1]).relative_to('inputs')
        if not (inputs / relative).is_file():
            parser.error(f'Missing data input {relative}. Extract both release assets before running.')

    def run(script, options):
        subprocess.run([sys.executable, str(root / 'src' / script), '--inputs', str(inputs), *options], check=True)

    compute = ['--batch', str(args.batch)]
    if args.device:
        compute.extend(['--device', args.device])
    run('analysis.py', ['--out', str(out / 'ai'), *compute])
    run('analysis.py', ['--out', str(out / 'null_archived_identity'), '--stages', 'nulls',
                        '--null-identity', 'archived-row', *compute])
    run('pathways.py', ['--results', str(out), '--out', str(out / 'pathways')])
    run('check_study.py', ['--results', str(out)])


if __name__ == '__main__':
    main()
