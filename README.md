# Shared Autonomy Lab

Setup (Python 3.11-3.13): `python setup.py`.
Open this folder in VS Code, open `main.py`, and press Run.

Controls: Enter starts/resumes; Space holds; R resets; Esc exits; B toggles
assistance; C changes camera; V toggles velocity arrows. W/S, A/D, E/Q translate
along base X/Y/Z; I/K, J/L, U/O rotate around base X/Y/Z.
Blue arrows show human motion, purple policy motion, orange combined motion.

Complete exactly four functions **manually**, in `shared_control.py`, in order:
1. `weighted_blending`: combine human and policy commands using alpha.
2. `vector_magnitude`: calculate Euclidean length yourself.
3. `cosine_similarity`: calculate directional agreement yourself; return zero if either vector is zero.
4. `operator_opposition`: decide when both motion thresholds and the cosine threshold indicate opposition.

Use NumPy basic operations, but not ready-made norm or cosine functions. Do not
edit the simulation, renderer, timing logic or tests. You have about 30 minutes.
Unfinished functions return None; direct control remains available.

Tests: `python tests.py`. Initially the four exercise groups fail and infrastructure
passes. Run one group with `python tests.py --exercise 1` (or 2, 3, 4), or only
infrastructure with `python tests.py --infrastructure`.

Derived from [intent-preserving-teleop](https://github.com/matveho/intent-preserving-teleop)
by Matvey Okoneshnikov, Dominik Vrbanek and Graeme Aniskowicz.
