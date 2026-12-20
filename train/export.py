import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import phenomap`
from module import PhenoMapTraining


def main():
    parser = argparse.ArgumentParser(description='Save the PhenoMap weights of a training checkpoint, '
                                                 'loadable with phenomap.load_phenomap(out).')
    parser.add_argument('checkpoint')
    parser.add_argument('out')
    args = parser.parse_args()
    module = PhenoMapTraining.load_from_checkpoint(args.checkpoint, map_location='cpu', weights_only=False)
    module.phenomap.save_pretrained(args.out)


if __name__ == '__main__':
    main()
