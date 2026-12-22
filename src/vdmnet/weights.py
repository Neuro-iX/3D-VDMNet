"""Find, verify and load the pretrained 3D-VDMNet checkpoint.

Search order; every candidate must have the recorded SHA-256:

1. ``--weights`` / ``weights=``
2. the environment variable ``VDMNET_WEIGHTS``
3. ``model_weights/best_model.pth`` in a source checkout of the repository
4. the user cache, ``<user cache>/vdmnet/v1/best_model.pth`` (``vdmnet download-model``)

``vdmnet download-model`` accepts the checkpoint itself or the archived ``checkpoints.zip``;
the archive is verified, and ``best_model.pth`` is extracted and verified again.

Loading follows ``load_best_model`` of the original code: ``torch.load(weights_only=True)``,
unwrapping of ``model_state_dict``/``state_dict``, strict ``load_state_dict`` into
``UNetSimple(2, 1)``, ``eval()``.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

CHECKPOINT_SHA256 = "397503345e4034ce7fc8a14169cf45f3e5adc3d165792c8b6153c8a2a9135513"
CHECKPOINT_SIZE = 5_789_244
CHECKPOINT_NAME = "best_model.pth"
CACHE_SUBDIR = "v1"

# checkpoints.zip of the model archive: a single entry, best_model.pth.
ARCHIVE_NAME = "checkpoints.zip"
ARCHIVE_SHA256 = "b2611765c44c830245cbb769947bda39bc30897edda613b6c0f4b950b542943d"

# checkpoints.zip in the version 1.0.0 Zenodo record (doi:10.5281/zenodo.25541573).
DEFAULT_DOWNLOAD_URL: str | None = (
    "https://zenodo.org/api/records/25541573/files/checkpoints.zip/content")


class WeightsError(RuntimeError):
    pass


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def cache_path() -> Path:
    from platformdirs import user_cache_dir
    return Path(user_cache_dir("vdmnet")) / CACHE_SUBDIR / CHECKPOINT_NAME


def _repo_checkpoint() -> Path:
    # src/vdmnet/weights.py -> repository root (source checkout or editable install only)
    return Path(__file__).resolve().parents[2] / "model_weights" / CHECKPOINT_NAME


def candidate_paths(weights=None):
    """Candidates in search order as (source label, path)."""
    out = []
    if weights:
        out.append(("argument", Path(weights)))
    env = os.environ.get("VDMNET_WEIGHTS")
    if env:
        out.append(("VDMNET_WEIGHTS", Path(env)))
    out.append(("repository", _repo_checkpoint()))
    out.append(("cache", cache_path()))
    return out


def verify(path) -> str:
    """Return the SHA-256 of ``path`` or raise WeightsError if it is not the original checkpoint."""
    path = Path(path)
    if not path.is_file():
        raise WeightsError(f"Checkpoint not found: {path}")
    digest = sha256_file(path)
    if digest != CHECKPOINT_SHA256:
        raise WeightsError(
            f"Checkpoint {path} has SHA-256 {digest}, expected {CHECKPOINT_SHA256}. "
            "Only the original 3D-VDMNet checkpoint is supported.")
    return digest


def find_weights(weights=None) -> tuple[Path, str, str]:
    """Return (path, sha256, source). An explicitly given path that fails is an error."""
    tried = []
    for source, p in candidate_paths(weights):
        if source in ("argument", "VDMNET_WEIGHTS"):
            return p, verify(p), source          # explicit choices must be valid
        if p.is_file():
            return p, verify(p), source
        tried.append(str(p))
    raise WeightsError(
        "The 3D-VDMNet checkpoint was not found. Looked in:\n  " + "\n  ".join(tried) +
        "\nProvide it with --weights FILE, set VDMNET_WEIGHTS, or run "
        "`vdmnet download-model --from-file FILE` / `--url URL` to place it in the cache.")


def load_model(weights=None, device="cpu"):
    """Build ``UNetSimple(2, 1)``, load the verified checkpoint strictly and set eval mode."""
    import torch
    from .historical.model import UNetSimple

    path, digest, source = find_weights(weights)
    device = torch.device(device)
    model = UNetSimple(in_channels=2, out_channels=1).to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    elif isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state)          # strict
    model.eval()
    model.vdmnet_checkpoint = {"path": str(path), "sha256": digest, "source": source}
    return model


def _extract_checkpoint(archive, out_dir) -> Path:
    """Extract ``best_model.pth`` from ``checkpoints.zip`` into a temporary file in ``out_dir``."""
    with zipfile.ZipFile(archive) as zf:
        entries = zf.infolist()
        if len(entries) != 1 or entries[0].filename != CHECKPOINT_NAME:
            names = ", ".join(e.filename for e in entries) or "none"
            raise WeightsError(f"{ARCHIVE_NAME} should contain only {CHECKPOINT_NAME}; found: {names}")
        info = entries[0]
        if info.file_size != CHECKPOINT_SIZE:
            raise WeightsError(f"{CHECKPOINT_NAME} in the archive has {info.file_size} bytes, "
                               f"expected {CHECKPOINT_SIZE}.")
        # the entry is written to a file we name, never to the path stored in the archive
        with tempfile.NamedTemporaryFile(dir=out_dir, delete=False, suffix=".part") as tmp:
            out = Path(tmp.name)
            try:
                with zf.open(info) as src:
                    shutil.copyfileobj(src, tmp)
            except Exception:
                tmp.close()
                out.unlink(missing_ok=True)
                raise
    return out


def install_checkpoint(url=None, from_file=None, dest=None) -> Path:
    """Copy or download the checkpoint (or ``checkpoints.zip``) into the cache (or ``dest``).

    Nothing is stored unless the SHA-256 matches the original checkpoint or, for the archive,
    both the archive and the extracted checkpoint match.
    """
    if url and from_file:
        raise WeightsError("Give either --url or --from-file, not both.")
    if not url and not from_file:
        url = DEFAULT_DOWNLOAD_URL
        if not url:
            raise WeightsError(
                "No download location is configured yet. Use --from-file FILE (checkpoints.zip or "
                "best_model.pth) or --url URL.")
    target = Path(dest) / CHECKPOINT_NAME if dest else cache_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        try:
            if from_file:
                with open(from_file, "rb") as src:
                    shutil.copyfileobj(src, tmp)
            else:
                with urllib.request.urlopen(url) as resp:   # noqa: S310 (explicit user URL)
                    shutil.copyfileobj(resp, tmp)
        except BaseException:
            # failed or interrupted copy: remove only this call's temporary file
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise
    digest = sha256_file(tmp_path)
    if digest == ARCHIVE_SHA256:
        archive_path = tmp_path
        try:
            tmp_path = _extract_checkpoint(archive_path, target.parent)
        finally:
            archive_path.unlink(missing_ok=True)
    elif digest != CHECKPOINT_SHA256:
        tmp_path.unlink(missing_ok=True)
        raise WeightsError(f"{from_file or url} is neither the original 3D-VDMNet checkpoint "
                           f"nor {ARCHIVE_NAME} (SHA-256 {digest}); nothing was stored.")
    try:
        verify(tmp_path)
    except WeightsError:
        tmp_path.unlink(missing_ok=True)
        raise WeightsError(f"The checkpoint extracted from {from_file or url} is not the original "
                           f"3D-VDMNet checkpoint; nothing was stored.") from None
    os.replace(tmp_path, target)
    return target
