# Validation

Verified on 2026-12-07 using Windows Python 3.13.11 and WSL Ubuntu Python 3.12.3.

| Check | Evidence |
|---|---|
| Fresh Windows clone | `setup.py` installed dependencies, fetched pinned assets and initialized/stepped simulation |
| CPU operation | PyTorch `2.7.1+cpu`; `torch.version.cuda` is `None` |
| Windows automated checks | 9 tests passed, including reset, transforms, input mapping, blending, hold, limits, real bottom contact, force/jam status, missing models and chunk aggregation |
| Linux state-only checks | 9 tests passed with CPU PyTorch 2.7.1+cpu; `main.py --check` passed |
| Dependency consistency | `python -m pip check` passed on fresh Windows installation |
| Physics preservation | 20 seeds × 20 steps matched original revision `08d2ae8`, including joint positions, constrained commands and status; maximum joint difference was zero |
| Inference refactor compatibility | Original and refactored ACT/MLP outputs matched exactly with disposable test weights and checkpoint structures; these are not trained policies |
| Display | Windows window and numerical overlay rendered and were visually inspected |
| Original repository | No changes or pushes; local upstream push URL disabled |

## Limits of verification

The actual three pretrained checkpoints are unavailable. Their CPU inference,
latency, insertion success, model downloads, and redistribution permissions cannot
be verified. No weights are bundled and no replacement policy is provided.

Linux desktop rendering and macOS execution have not been tested. Windows physical
keyboard interaction is awaiting instructor confirmation. Headless tests validate
input mappings, not desktop key delivery. The original dynamics preserve their
original numerical tolerances and limitations.

State-only tests do not require an OpenGL display. Interactive use needs a working
desktop/OpenGL driver. Slow rendering or future policy inference may reduce the
wall-clock control rate; simulated time retains the original timestep.
