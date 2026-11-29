C audit of PR #295 (design/264 9.7). Run from the repository root (numpy only):
  python audit/p295/hole.py    # random search with the rule code of design/checks/264_probe_guard.py
  python audit/p295/hole2.py   # classify the remaining PASS and test a stricter reading of the linearity intervals
