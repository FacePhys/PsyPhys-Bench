"""Locate an index item's source in the user's copy of a dataset.

An item's `source` is one of
  {"file": <path under the dataset root>}
  {"archive": <archive file name>, "member": <path inside it>}   the member may also be found already extracted
  {"key": {"sha256_first_mib", "size"}}   datasets whose file paths encode the label (CEW, ZJU Eyeblink,
                                          Columbia Gaze, UTA-RLDD, MMPD): the file is found by content
"""
import hashlib
import os
import tarfile
import zipfile
from pathlib import Path

_open = {}


def file_key(path):
    with open(path, 'rb') as f:
        head = f.read(1 << 20)
    return hashlib.sha256(head).hexdigest(), os.path.getsize(path)


class KeyIndex:
    """content key -> path for every file under root whose name ends with one of `suffixes`."""

    def __init__(self, root, suffixes):
        self.paths = {}
        for dirpath, _, names in os.walk(root):
            for n in names:
                if n.lower().endswith(suffixes):
                    p = os.path.join(dirpath, n)
                    self.paths[file_key(p)] = p

    def find(self, key):
        return self.paths.get((key['sha256_first_mib'], key['size']))


def extracted(root, member):
    """An archive member already extracted under root (GazeHub keeps Gaze360's images under Image/)."""
    for p in (Path(root) / member, Path(root) / 'Image' / member):
        if p.exists():
            return p
    return None


def path_of(source, root, keys=None):
    """Filesystem path of a file source (or of an extracted member, or a keyed file)."""
    if 'key' in source:
        p = keys.find(source['key'])
        if p is None:
            raise FileNotFoundError(f"no file with key {source['key']['sha256_first_mib'][:12]} under {root}")
        return p
    if 'file' in source:
        return str(Path(root) / source['file'])
    p = extracted(root, source['member'])
    if p is None:
        raise FileNotFoundError(Path(root) / source['member'])
    return str(p)


def read(source, root, keys=None):
    """Bytes of a source; archive members are read from the archive when they are not extracted."""
    if 'archive' in source:
        p = extracted(root, source['member'])
        if p is not None:
            return p.read_bytes()
        archive = str(Path(root) / source['archive'])
        if archive not in _open:
            _open[archive] = zipfile.ZipFile(archive) if zipfile.is_zipfile(archive) else tarfile.open(archive)
        a = _open[archive]
        return a.read(source['member']) if isinstance(a, zipfile.ZipFile) else a.extractfile(source['member']).read()
    return Path(path_of(source, root, keys)).read_bytes()
