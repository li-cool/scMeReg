"""Non-training, explicit-provenance reuse helpers. No old-root fallback."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def local_path(root, value):
    root = Path(root).resolve()
    path = Path(value)
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError('Path is outside the active workspace: ' + str(path))
    return path


def safe_output(root, value):
    path = local_path(root, value)
    rel = path.relative_to(Path(root).resolve())
    allowed = ('biological_validation/recomputed_reference/',
               'benchmark/recomputed_reference/', 'reports/reuse/validation/')
    if not any(str(rel).startswith(prefix) for prefix in allowed):
        raise ValueError('Analysis output must be separate from imported references: ' + str(rel))
    if path.exists() and any(path.iterdir()):
        raise FileExistsError('Refusing to overwrite output: ' + str(path))
    return path


def copy_verified(source, destination):
    source, destination = Path(source), Path(destination)
    if source.is_symlink() or not source.is_file():
        raise ValueError('Migration source must be a regular, physical file: ' + str(source))
    before = digest(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or not destination.is_file() or digest(destination) != before:
            raise FileExistsError('Refusing to replace an existing file: ' + str(destination))
        action = 'already_identical'
    else:
        fd, name = tempfile.mkstemp(prefix='.copy-', dir=str(destination.parent))
        os.close(fd)
        tmp = Path(name)
        try:
            shutil.copy2(source, tmp)
            if digest(tmp) != before or digest(source) != before:
                raise RuntimeError('Source changed during migration: ' + str(source))
            # Hard-link only our verified temporary copy, never the source.
            os.link(str(tmp), str(destination))
        finally:
            tmp.unlink()
        action = 'copied'
    return {'source': str(source), 'destination': str(destination), 'bytes': source.stat().st_size,
            'source_sha256': before, 'destination_sha256': digest(destination), 'action': action}


def summarize_model_seeds(frame, metrics):
    """Average cluster seeds first, then report variation between model fits."""
    groups = ['method'] + [c for c in ('dataset', 'label_level') if c in frame]
    per_model = frame.groupby(groups + ['model_seed'])[metrics].mean().reset_index()
    out = per_model.groupby(groups)[metrics].agg(['mean', 'std']).reset_index()
    out.columns = [('_'.join(c).rstrip('_').replace('_std', '_std_model_seed')
                    if isinstance(c, tuple) else c) for c in out.columns]
    counts = per_model.groupby(groups).size().rename('n_model_seeds').reset_index()
    return out.merge(counts, on=groups, validate='one_to_one')
