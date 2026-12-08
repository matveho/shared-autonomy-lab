# Trained policies

Original checkpoints are not in Git and have not been recovered. Keyboard control
works; assistance is unavailable until the original files are placed here:

- wall-projected-act.pt
- wall-projected-mlp.pt
- wall-projected-mlp-seed1.pt

Run `python main.py --check --require-policy` to verify CPU inference.
Do not rename unrelated models. The loader preserves normalization, observation
history, hole-frame transforms and peg-roll removal. Training-only posterior
tensors are excluded when loading ACT weights.

Automatic downloads require the actual files and verified redistribution
permissions. No policies were retrained or substituted.
