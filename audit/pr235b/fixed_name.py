"""E.MISSING の上書きだけを直した（実行時に差し替えた）場合の結果。残る穴を分ける。"""
import runpy, sys
sys.path.insert(0, "tests")
from cases import r0_eval as E
from cases import r0_eval_judge as J
E.MISSING = J.MISSING
runpy.run_path("audit/pr235b/adversarial.py", run_name="__main__")
