"""Select this folder's environment when main.py is run from VS Code or a terminal."""
from pathlib import Path
import os
import subprocess
import sys


def ensure_environment():
    root = Path(__file__).resolve().parent
    environment = root / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if Path(sys.prefix).resolve() == environment.resolve():
        return
    if not python.is_file():
        raise SystemExit("Run python setup.py once in this folder, then run main.py again.")
    raise SystemExit(subprocess.call([str(python), str(root / "main.py"), *sys.argv[1:]], cwd=root))
