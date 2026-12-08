"""Install CPU dependencies and retrieve the original pinned robot assets."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MENAGERIE_COMMIT = '370c43965323c0944b433b202aac5058b5f907a9'


def main():
    if sys.prefix == sys.base_prefix:
        raise SystemExit('Create and activate a virtual environment first: python -m venv .venv')
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise SystemExit('Use Python 3.11, 3.12, or 3.13 for these pinned dependencies.')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(ROOT / 'requirements.txt')], check=True)
    command = [sys.executable, '-m', 'pip', 'install', 'torch==2.7.1']
    if sys.platform != 'darwin':
        command += ['--index-url', 'https://download.pytorch.org/whl/cpu']
    subprocess.run(command, check=True)
    destination = ROOT / 'assets/kinova_gen3'
    if not (destination / 'gen3.xml').exists():
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary) / 'menagerie'
            subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout',
                'https://github.com/google-deepmind/mujoco_menagerie.git', str(checkout)], check=True)
            subprocess.run(['git', 'sparse-checkout', 'set', 'kinova_gen3'], cwd=checkout, check=True)
            subprocess.run(['git', 'checkout', MENAGERIE_COMMIT], cwd=checkout, check=True)
            destination.parent.mkdir(exist_ok=True)
            shutil.copytree(checkout / 'kinova_gen3', destination, dirs_exist_ok=True)
    from config import MODEL_PATHS
    missing = [p.name for p in MODEL_PATHS if not p.is_file()]
    if missing:
        print('Trained policies not recovered:', ', '.join(missing))
        print('Keyboard simulation works. See models/README.md.')
    subprocess.run([sys.executable, str(ROOT / 'main.py'), '--check'], check=True)


if __name__ == '__main__':
    main()
