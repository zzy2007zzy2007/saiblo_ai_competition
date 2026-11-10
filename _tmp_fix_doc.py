import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
repo = Path(".")
old = subprocess.run(["git", "show", "b0d6d19:docs/pnet_cd0_output_20261107.md"],
                     capture_output=True, check=True).stdout.decode("utf-8")
add = Path("_tmp_doc_qv.md").read_text(encoding="utf-8")
if "## §6" not in old or "## §7" in old:
    raise SystemExit(f"unexpected base doc (has §6={('## §6' in old)}, has §7={('## §7' in old)})")
Path("docs/pnet_cd0_output_20261107.md").write_text(old.rstrip("\n") + "\n" + add, encoding="utf-8")
txt = Path("docs/pnet_cd0_output_20261107.md").read_text(encoding="utf-8")
print("lines:", txt.count("\n") + 1, "| has §7:", "## §7" in txt, "| mojibake:", "閳" in txt)
