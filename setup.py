"""One-command local setup: python setup.py."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import venv

ROOT = Path(__file__).resolve().parent
ARCHIVE_URL = "https://github.com/matveho/intent-preserving-teleop/raw/recovery-v1/recovery/policy.tar.xz"
ARCHIVE_SHA256 = "6cc40f2d9a13d553547981b05df3dcbd665587466e686db9b328d6724f42141a"
MODEL_NAMES = ("wall-projected-act.pt", "wall-projected-mlp.pt", "wall-projected-mlp-seed1.pt")


def recover_files():
    manifest = json.loads((ROOT / "models/checksums.json").read_text())
    asset_manifest = json.loads((ROOT / "models/asset-checksums.json").read_text())
    missing = [name for name in MODEL_NAMES if not (ROOT / "models" / name).is_file()]
    if missing or any(not (ROOT / "assets/kinova_gen3" / name).is_file() for name in asset_manifest):
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "policy.tar.xz"
            print("Downloading verified original policies and robot assets...", flush=True)
            urllib.request.urlretrieve(ARCHIVE_URL, archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
                raise RuntimeError("Recovery archive checksum mismatch; nothing extracted")
            with tarfile.open(archive) as stream:
                for member in stream.getmembers():
                    name = Path(member.name).name
                    if member.name.startswith("runs/campaign-20261205T221558/frozen/models/") and name in MODEL_NAMES:
                        destination = ROOT / "models" / name
                    elif member.name.startswith("assets/mujoco_menagerie/kinova_gen3/"):
                        relative = Path(member.name.split("kinova_gen3/", 1)[1])
                        if relative.is_absolute() or ".." in relative.parts:
                            raise RuntimeError("Invalid asset path in archive")
                        destination = ROOT / "assets/kinova_gen3" / relative
                    else:
                        continue
                    if not member.isfile():
                        raise RuntimeError("Expected regular recovery files")
                    payload = stream.extractfile(member).read()
                    if destination.exists() and destination.read_bytes() != payload:
                        raise RuntimeError(f"Existing file differs: {destination}")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(payload)
    for name in MODEL_NAMES:
        if hashlib.sha256((ROOT / "models" / name).read_bytes()).hexdigest() != manifest[name]:
            raise RuntimeError(f"Checkpoint checksum mismatch: {name}")

    for name, checksum in asset_manifest.items():
        if hashlib.sha256((ROOT / "assets/kinova_gen3" / name).read_bytes()).hexdigest() != checksum:
            raise RuntimeError(f"Robot asset checksum mismatch: {name}")


def main():
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise SystemExit("Use Python 3.11, 3.12 or 3.13 for this classroom environment.")
    environment = ROOT / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        print("Creating project environment...", flush=True)
        try:
            venv.EnvBuilder(with_pip=True).create(environment)
        except subprocess.CalledProcessError:
            # Some Linux distributions omit ensurepip. This needs no administrator access.
            with tempfile.TemporaryDirectory() as temporary:
                archive = Path(temporary) / "virtualenv.pyz"
                urllib.request.urlretrieve("https://bootstrap.pypa.io/virtualenv.pyz", archive)
                subprocess.run([sys.executable, str(archive), str(environment)], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)
    command = [str(python), "-m", "pip", "install", "torch==2.7.1"]
    if sys.platform != "darwin":
        command += ["--index-url", "https://download.pytorch.org/whl/cpu"]
    subprocess.run(command, check=True)
    recover_files()
    vscode = ROOT / ".vscode"
    vscode.mkdir(exist_ok=True)
    relative_python = "${workspaceFolder}/.venv/" + ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    settings = {"python.defaultInterpreterPath": relative_python,
                "python.terminal.activateEnvironment": True, "python.terminal.executeInFileDir": True}
    (vscode / "settings.json").write_text(json.dumps(settings, indent=2)+"\n")
    launch = {"version": "0.2.0", "configurations": [{"name": "Run lab", "type": "debugpy",
        "request": "launch", "program": "${workspaceFolder}/main.py", "python": relative_python,
        "cwd": "${workspaceFolder}", "console": "integratedTerminal"}]}
    (vscode / "launch.json").write_text(json.dumps(launch, indent=2)+"\n")
    (vscode / "extensions.json").write_text(json.dumps({"recommendations": ["ms-python.python", "ms-python.debugpy"]}, indent=2)+"\n")
    code = shutil.which("code")
    if code:
        installed = subprocess.run([code, "--list-extensions"], capture_output=True, text=True, check=True).stdout.lower().splitlines()
        for extension in ("ms-python.python", "ms-python.debugpy"):
            if extension not in installed:
                subprocess.run([code, "--install-extension", extension], check=True)
    else:
        print("VS Code configuration written. Install the recommended Python extension when VS Code opens.")
    subprocess.run([str(python), str(ROOT / "main.py"), "--check", "--require-policy"], cwd=ROOT, check=True)
    print("Ready. Open main.py in VS Code and press Run.")


if __name__ == "__main__":
    main()
