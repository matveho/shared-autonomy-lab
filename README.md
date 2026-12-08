# Shared Autonomy Lab

A keyboard-controlled Kinova Gen3 peg-in-hole simulation for exploring robot
control and learned assistance. Start with `main.py`, then modify `controller.py`
and `shared_control.py`.

## Install and launch

Install Python 3.11–3.13 and Git, then:

```text
git clone https://github.com/matveho/shared-autonomy-lab.git
cd shared-autonomy-lab
python -m venv .venv
```

Activate on Windows Command Prompt with `.venv\Scripts\activate.bat`, or on
Linux/macOS with `source .venv/bin/activate`. In PowerShell you can use the
interpreter directly without changing execution policy:

```powershell
.\.venv\Scripts\python setup.py
.\.venv\Scripts\python main.py
```

After activation on other terminals:

```text
python setup.py
python main.py
```

Setup installs CPU PyTorch and downloads the original pinned Kinova model from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
A desktop with OpenGL is needed for the window. A dedicated GPU is unnecessary.

**Trained checkpoints are currently missing.** The keyboard baseline works;
assistance requires the three original files described in [models/README.md](models/README.md).
The program never substitutes untrained predictions.

## Controls

| Key | Effect |
|---|---|
| Enter | Start/resume |
| Space | Hold all commanded motion |
| R | Reset the same seed |
| Esc | Stop and close |
| B | Toggle assistance, when models are available |
| C | Cycle diagonal, alignment, overview cameras |
| W/S, A/D, E/Q | Positive/negative base X, Y, Z motion |
| I/K, J/L, U/O | Positive/negative base X, Y, Z rotation |

Hold movement keys; release them to stop your input. With assistance enabled,
zero human input can still produce policy motion: use Space for an explicit hold.
Losing window focus also holds. A completed or failed attempt requires reset.
Choose another task with `python main.py --seed 3`.

## Repository map

- `main.py`: observation → input → prediction → blending → physics → display.
- `simulation.py`: task geometry, dynamics, inverse kinematics and motion limits.
- `config.py`: settings, commands and observations.
- `observations.py`: policy features and coordinate transformations.
- `policy.py`: inference, action chunks, temporal aggregation and ensemble disagreement.
- `controller.py`, `shared_control.py`: student input and arbitration edit points.
- `interface.py`: single-window rendering and controls.
- `models/`, `assets/`: trained policies and downloaded robot assets.
- `tests/`: essential mathematical and simulation checks.

Run `python -m unittest discover -s tests -v` and `python main.py --check`.
Use `--check --require-policy` to require actual CPU policy inference.

## Student investigation

Adapt the interface so the operator chooses insertion depth while assistance
handles alignment and orientation. Investigate approach, stopping, retraction,
hold and reset. Compare the behaviour with this scalar-blending baseline.

## Attribution

Derived from [intent-preserving-teleop](https://github.com/matveho/intent-preserving-teleop)
by Matvey Okoneshnikov, Dominik Vrbanek and Graeme Aniskowicz. Original Git history
and contributor attribution are retained. Robot assets retain their upstream
license files. See [ARCHITECTURE.md](ARCHITECTURE.md) for the control pipeline.

If Ubuntu's Python lacks `venv` support and you cannot install system packages,
use the official PyPA virtualenv zipapp, without administrator permissions:

```bash
curl -fL https://bootstrap.pypa.io/virtualenv.pyz -o virtualenv.pyz
python3 virtualenv.pyz .venv
source .venv/bin/activate
python setup.py
```

See [VALIDATION.md](VALIDATION.md) for tested platforms and current limitations.
