"""Pinned public checkpoint download and SHA-256 validation (no authentication)."""
import hashlib
import json
from pathlib import Path
import urllib.request
import time
ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / 'CHECKPOINTS.json').read_text())
_VERIFIED = {}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()

def validate_file(path, expected):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}; run python prepare_scm_2026.py.')
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns, expected)
    if key not in _VERIFIED:
        if sha256(path) != expected:
            raise ValueError(f'Checkpoint SHA256 mismatch: {path}. Remove this file and run prepare again.')
        _VERIFIED[key] = True
    return path

def checkpoint(key, root='model_cache'):
    spec = MANIFEST[key]
    path = validate_file(Path(root) / spec['local'], spec['sha256'])
    if 'config' in spec:
        validate_file(path.with_name(spec['config']['file']), spec['config']['sha256'])
    return path

def download(url, path, expected):
    path = Path(path)
    if path.is_file():
        validate_file(path, expected)
        print(f'Verified: {path}', flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.partial')
    for attempt in range(3):
        try:
            print(f'Downloading: {path} (attempt {attempt+1}/3)', flush=True)
            request = urllib.request.Request(url, headers={'User-Agent': 'SCM-2026-academic-benchmark'})
            with urllib.request.urlopen(request, timeout=60) as source, partial.open('wb') as out:
                while block := source.read(4 * 1024 * 1024):
                    out.write(block)
            validate_file(partial, expected)
            partial.replace(path)
            print(f'Verified: {path}', flush=True)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt+1))

def prepare_all(root='model_cache'):
    for key, spec in MANIFEST.items():
        path = Path(root) / spec['local']
        download(spec['url'], path, spec['sha256'])
        if 'config' in spec:
            config = spec['config']
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{config['file']}"
            download(url, path.with_name(config['file']), config['sha256'])
    from scm_2026_models import swift_checkpoint
    swift_checkpoint(Path(root) / 'swift.ckpt')
