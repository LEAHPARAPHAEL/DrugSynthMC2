"""Versioned models on disk: `<dir>/v000001/{model.joblib, meta.json}` and a `latest` file holding the number of
the newest version. Writers publish a version by renaming a finished folder, then replacing `latest` (atomic on a
local or shared filesystem), so a reader never sees a half-written model."""

import hashlib
import json
import os
import shutil
import tempfile


class ModelStore:
    def __init__(self, directory):
        self.dir = directory

    def _version_dir(self, version):
        return os.path.join(self.dir, f"v{version:06d}")

    def latest(self):
        """Newest version number, or None when the store is empty."""
        try:
            with open(os.path.join(self.dir, "latest")) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return None

    def save(self, model, meta):
        """Store `model` (with `meta`, a JSON-able dict) as the next version; returns its number."""
        import joblib

        os.makedirs(self.dir, exist_ok=True)
        version = (self.latest() or 0) + 1
        tmp = tempfile.mkdtemp(dir=self.dir, prefix=".tmp_")
        joblib.dump(model, os.path.join(tmp, "model.joblib"), compress=3)
        with open(os.path.join(tmp, "meta.json"), "w") as f:
            json.dump({**meta, "version": version}, f, indent=1)
        target = self._version_dir(version)
        shutil.rmtree(target, ignore_errors=True)
        os.replace(tmp, target)
        pointer = os.path.join(self.dir, f"latest.{os.getpid()}.tmp")
        with open(pointer, "w") as f:
            f.write(str(version))
        os.replace(pointer, os.path.join(self.dir, "latest"))
        return version

    def load(self, version):
        import joblib

        return joblib.load(os.path.join(self._version_dir(version), "model.joblib"))

    def meta(self, version):
        with open(os.path.join(self._version_dir(version), "meta.json")) as f:
            return json.load(f)

    def digest(self, version):
        """Short digest of the model file: part of the score-cache key, so a replaced model never reads old scores."""
        h = hashlib.sha1()
        with open(os.path.join(self._version_dir(version), "model.joblib"), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:12]
