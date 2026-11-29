"""E (QA) independent probes of PR #235. Run: PYTHONPATH=<tree of the PR> python <probe>.py (cwd = that tree)."""
import copy, json, math, os, sys
sys.path.insert(0, os.getcwd())
os.environ.setdefault("OMP_NUM_THREADS", "1")
from cases import r0_eval as E

CONF = E.config("r0")
