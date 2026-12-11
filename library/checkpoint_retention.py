"""Retention of completed epoch checkpoints in the shared Jina trainer."""

import logging
from pathlib import Path
import re
import shutil


logger = logging.getLogger(__name__)


def validate_epoch_retention(args):
    for name in ("save_last_n_epochs", "save_last_n_epochs_state"):
        value = getattr(args, name, None)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"--{name} must be a positive integer; omit it to keep all epoch checkpoints")


def _direct_child(path, directory):
    # Never traverse symlinks/junctions or recursively delete outside the exact
    # output directory. This check also rejects a redirected state directory.
    return not path.is_symlink() and path.resolve() == directory / path.name


def _prune(directory, prefixes, epoch, keep, *, states=False):
    if keep is None or not prefixes:
        return []
    if type(keep) is not int or keep < 1:
        raise ValueError("Epoch checkpoint retention must be a positive integer")
    suffix = "-state" if states else ".safetensors"
    for prefix in prefixes:
        current = directory / f"{prefix}-epoch-{epoch:06d}{suffix}"
        if not _direct_child(current, directory) or not (current.is_dir() if states else current.is_file()):
            logger.warning("Skipping epoch retention: completed checkpoint is missing or redirected: %s", current)
            return []
    patterns = [re.compile(re.escape(prefix) + r"-epoch-(\d{6,})" + re.escape(suffix)) for prefix in prefixes]
    checkpoints = {}
    for path in directory.iterdir():
        match = next((match for pattern in patterns if (match := pattern.fullmatch(path.name))), None)
        if match is None or int(match[1]) > epoch or not _direct_child(path, directory):
            continue
        if not (path.is_dir() if states else path.is_file()):
            continue
        checkpoints.setdefault(int(match[1]), []).append(path)
    removed = []
    for old_epoch in sorted(checkpoints)[:-keep]:
        for path in checkpoints[old_epoch]:
            # Recheck the resolved absolute target immediately before deletion.
            if not _direct_child(path, directory):
                continue
            try:
                if states:
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except FileNotFoundError:
                continue
            except OSError as error:
                logger.warning("Could not remove old epoch checkpoint %s: %s", path, error)
            else:
                removed.append(path)
                logger.info("Removed old epoch checkpoint: %s", path)
    return removed


def prune_epoch_checkpoints(output_dir, prefixes, epoch, keep, *, state_prefix=None, keep_states=None):
    """Prune only exact checkpoint names up to the successfully saved epoch.

    Multiple weight prefixes belong to the same full-training save. State
    retention is independent; the caller supplies its resolved override/default.
    Final, step, unrelated and future checkpoints never match this policy.
    """
    directory = Path(output_dir).resolve(strict=True)
    removed = _prune(directory, prefixes, epoch, keep)
    if state_prefix is not None:
        removed += _prune(directory, [state_prefix], epoch, keep_states, states=True)
    return removed
