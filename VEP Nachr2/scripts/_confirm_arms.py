"""Re-run chosen arms of an idea script on fresh seeds 10-19.  python scripts/_confirm_arms.py module 'arm1;arm2' out.json"""
import sys, importlib; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
mod = importlib.import_module(sys.argv[1]); from screen_arms import run_arms, RESULTS_DIR
arms = {"ref": {}} | {k: mod.ARMS[k] for k in sys.argv[2].split(";")}
run_arms(arms, list(range(10, 20)), str(RESULTS_DIR / sys.argv[3]))
