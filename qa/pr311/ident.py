"""E: PR 311 — scan every string in the committed JSON files (and the note) for identifiers."""
import json, re, socket, sys, collections
files = sys.argv[1:]
pats = {"absolute path": re.compile(r"(?<![\w.])/(root|home|tmp|var|opt|srv|mnt|usr|etc)/"), "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
        "session / trigger id": re.compile(r"\b(session|trig|env)_[0-9A-Za-z]{10,}"), "uuid": re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"),
        "ip address": re.compile(r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?:\.\d{1,3})?\b"), "token-like": re.compile(r"\b(ghp_|gho_|github_pat_|sk-ant-|AKIA)[\w-]{8,}"),
        "host name": re.compile(re.escape(socket.gethostname()), re.I), "GPU uuid": re.compile(r"GPU-[0-9a-f]{8}-")}
for f in files:
    hits = collections.Counter(); keys = collections.Counter()
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items(): walk(str(k)); walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
        elif isinstance(o, str):
            for n, p in pats.items():
                if p.search(o): hits[n] += 1
    walk(json.load(open(f)) if f.endswith(".json") else open(f).read())
    print("%-48s %s" % (f, dict(hits) or "no hits"))
d = json.load(open("docs/figures/v3_seeded_h_r0.json")); print("meta.environment:", d["meta"]["environment"])
