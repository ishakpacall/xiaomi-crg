"""Run the original benchmark with bounded retries for checkpoint file locks.

Place next to benchmark.py and models.py. Usage:
  python resume_windows.py train --family dl --device cuda
  python resume_windows.py test --device cuda

Only persistence is patched. Original files, splits, search budgets, training,
checkpoint payloads, and protocol fingerprint verification are preserved.
Persistent permission errors still fail; the previous checkpoint is retained.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time


PATCH_VERSION = 'checkpoint-io-retry-v1'


def replace_with_retry(source, destination, attempts=20):
    """Retry only permission/sharing errors, for at most about 33 seconds."""
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError as exc:
            if attempt == attempts - 1:
                raise PermissionError(
                    f'Checkpoint replacement still blocked: {destination}. '
                    f'Previous checkpoint retained; new temporary file: {source}. '
                    'Check for another training process or persistent folder permissions.'
                ) from exc
            if attempt == 0:
                print(f'[checkpoint I/O] File locked; retrying: {destination}', flush=True)
            time.sleep(min(0.1 * 2 ** attempt, 2.0))


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique file in the same directory; close it before replacement on Windows.
    with tempfile.NamedTemporaryFile(
        mode='wb', dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False
    ) as stream:
        temporary = Path(stream.name)
        writer(stream)
    # Keep the previous destination intact if replacement never succeeds.
    replace_with_retry(temporary, path)


def save_torch(path, state):
    import torch
    atomic_write(path, lambda stream: torch.save(state, stream))


def write_json(path, obj):
    payload = json.dumps(obj, indent=2, allow_nan=False).encode('utf-8')
    atomic_write(path, lambda stream: stream.write(payload))


@contextmanager
def output_lock(output):
    """Prevent simultaneous wrapper runs writing to the same output folder."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stream = open(output / '.checkpoint_io.lock', 'a+b')
    try:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Another wrapper process is using {output}. Run one writer at a time.') from exc
        yield
    finally:
        # Closing releases the OS lock, including after exceptions/interruption.
        stream.close()


def main():
    root = Path(__file__).resolve().parent
    if not (root / 'benchmark.py').is_file() or not (root / 'models.py').is_file():
        raise SystemExit('Place resume_windows.py in the same project folder as benchmark.py and models.py.')
    # Preserve the original benchmark's relative data/output paths.
    os.chdir(root)
    import benchmark
    benchmark.save_torch = save_torch
    benchmark.write_json = write_json
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--out', default='outputs/main')
    parser.add_argument('--smoke', action='store_true')
    options, _ = parser.parse_known_args()
    output = 'outputs/smoke' if options.smoke and options.out == 'outputs/main' else options.out
    if '-h' in sys.argv or '--help' in sys.argv:
        benchmark.main()
        return
    with output_lock(output):
        original_code = b''.join((root / name).read_bytes() for name in ['benchmark.py', 'models.py'])
        write_json(Path(output) / 'checkpoint_io_patch.json', {
            'patch_version': PATCH_VERSION,
            'wrapper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'original_code_sha256': hashlib.sha256(original_code).hexdigest(),
            'scope': 'Atomic file persistence only; original protocol fingerprint checks remain active.',
            'command': sys.argv[1:],
        })
        print('[checkpoint I/O] Retry enabled. Original benchmark protocol unchanged.', flush=True)
        benchmark.main()


if __name__ == '__main__':
    main()
