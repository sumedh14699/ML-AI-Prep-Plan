"""Executes one lesson code cell in a fresh process and saves any matplotlib figures as PNGs."""
import os
import runpy
import sys
import traceback

path = sys.argv[1]
figdir = os.environ.get("LABBENCH_FIGDIR", ".")
status = 0
try:
    runpy.run_path(path, run_name="__main__")
except SystemExit as e:
    if isinstance(e.code, str):  # sys.exit("message") is an error with a message
        print(e.code, file=sys.stderr)
        status = 1
    else:
        status = e.code or 0
except BaseException:
    traceback.print_exc()
    status = 1
finally:
    if "matplotlib.pyplot" in sys.modules:
        import matplotlib.pyplot as plt

        for i, n in enumerate(plt.get_fignums()):
            plt.figure(n).savefig(os.path.join(figdir, f"fig{i:02d}.png"), dpi=90, bbox_inches="tight")
        plt.close("all")
sys.exit(status)
