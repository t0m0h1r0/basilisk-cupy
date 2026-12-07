"""#422 B record 15, line 34: the type of a long run (over 2 hours) -- one record per case, so a stop keeps what is done
(stage 1b ran 1.5 days with nothing kept until the end). Not a rule: a helper the scripts use.

  store = CaseStore(outdir, code_sha=<SHA-256 of the scripts>, resume=False)
  for key in keys:
      if store.has(key):            # only with resume=True (opt-in), and only for the same code
          continue
      store.put(key, run_one(key))  # written atomically (tmp + rename) when the case is done
  records = store.load_all()        # store.read_back: how many came from an earlier process

The place must be empty unless resume=True; a resumed place must carry the same code SHA-256 (MANIFEST), else it
refuses (a record of other code is never read); the same for the run's settings (settings=). Keys are strings of [A-Za-z0-9_.=+-].
"""

from __future__ import annotations

import hashlib
import json
import os
import re

MANIFEST = "_manifest.json"
KEY = re.compile(r"^[A-Za-z0-9_.=+-]{1,120}$")


def code_sha(paths):
    """SHA-256 over the scripts' bytes (in the given order)."""
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


class CaseStore:
    def __init__(self, outdir, code_sha, resume=False, settings=None):
        """settings: the run's fixed settings (grids, ratios, ...) as JSON-able data; a resumed place must carry the
        same (C #592 7470856534: the code alone does not tell two settings apart)."""
        self.dir, self.code_sha, self.read_back = outdir, str(code_sha), 0
        self.settings = json.loads(json.dumps(settings, default=float)) if settings is not None else None
        os.makedirs(outdir, exist_ok=True)
        names = sorted(os.listdir(outdir))
        man = os.path.join(outdir, MANIFEST)
        if names and not resume:
            raise RuntimeError("the output place is not empty (resume=False): %s" % names[:3])
        if names:
            if not os.path.exists(man):
                raise RuntimeError("a resumed place without %s" % MANIFEST)
            m = json.load(open(man))
            got = m.get("code_sha")
            if got != self.code_sha:
                raise RuntimeError("a resumed place of other code (%s, now %s)" % (str(got)[:12], self.code_sha[:12]))
            if m.get("settings") != self.settings:
                raise RuntimeError("a resumed place of other settings")
        else:
            self._write(man, {"code_sha": self.code_sha, "settings": self.settings})

    def _path(self, key):
        if not KEY.match(key) or key == MANIFEST:
            raise ValueError("a bad key: %r" % key)
        return os.path.join(self.dir, key + ".json")

    @staticmethod
    def _write(path, obj):
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(obj, fh, ensure_ascii=False, default=float)
        os.replace(tmp, path)

    def has(self, key):
        return os.path.exists(self._path(key))

    def put(self, key, record):
        self._write(self._path(key), {"key": key, "code_sha": self.code_sha, "record": record})
        self._written_here = getattr(self, "_written_here", 0) + 1

    def get(self, key):
        obj = json.load(open(self._path(key)))
        if obj.get("code_sha") != self.code_sha or obj.get("key") != key:
            raise RuntimeError("a record of other code or key: %s" % key)
        return obj["record"]

    def load_all(self, keys):
        """{key: record} for the keys present; counts the ones not written by this process as read back."""
        out = {}
        for k in keys:
            if self.has(k):
                out[k] = self.get(k)
        self.read_back = len(out) - getattr(self, "_written_here", 0)
        return out
