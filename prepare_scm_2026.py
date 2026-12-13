import argparse
from scm_checkpoints import prepare_all
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint-root', default='model_cache')
    args = parser.parse_args()
    prepare_all(args.checkpoint_root)
    print('All five foundation checkpoints ready; PLE trains from scratch.')
