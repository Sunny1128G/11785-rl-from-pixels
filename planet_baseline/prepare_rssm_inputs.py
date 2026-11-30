"""Extract committed PlaNet artifacts without switching branches or overwriting files."""
import argparse
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref',default='c1a9cc3')
    p.add_argument('--output',type=Path,default=Path('runs/lyra_inputs'))
    args=p.parse_args()
    for seed in range(42,47):
        for filename in ('checkpoint.pt','metrics.npz'):
            source=f'results/dreamerv1-100k/comparison-100k/planet/seed_{seed}/{filename}'
            data=subprocess.check_output(['git','show',f'{args.ref}:{source}'])
            dest=args.output/f'seed_{seed}'/filename
            if dest.exists():
                if dest.read_bytes()!=data: raise RuntimeError(f'Existing file differs: {dest}')
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(data)
    print(f'Validated/extracted five checkpoints and metrics into {args.output}')


if __name__=='__main__': main()
