# AGS Injection Simulation Environment

Start julia inside the cloned repo's environment with `julia --project`

You may need to instantiate the environment inside julia with 
```
julia>  ]instantiate
```

## Python Gymnasium Environment

This package includes a Python gymnasium environment that interfaces with the
Julia beam-tracking simulation via [juliacall](https://github.com/JuliaPy/PythonCall.jl)
(the Python side of PythonCall.jl). All physics (machine, apertures, beam, tracking)
lives in `src/tracking.jl` — the single source of truth; `src/AGS_GymEnv.jl` is a thin
facade exposing only measurement/control primitives, and all RL logic (state assembly,
reward, action layout, knobs) lives in `ags_env.py`. To train an agent with
SciOptControlToolkit, use `helpers/soct_launcher.py` / the `ags-soct-run` console
script — see `docs/run_guide.md` for the full quickstart.

### Installation

```bash
conda activate <your-ml-env>
pip install juliacall==0.9.35         # must match the Manifest's PythonCall version
pip install -e /path/to/AGS-sim-env   # MUST be editable: the Julia project
                                      # (Project.toml/Manifest.toml/src/) lives
                                      # in this checkout
```

Then, to use it from SciOptControlToolkit like a built-in
(`python -m jlab_opt_control.drivers.run_continuous --env AGS-Injection-v2`), run:

```bash
ags-install-soct        # idempotent; optional arg: path to the SOCT checkout
```

It inserts a guarded `import helpers.ags_gymnasium_registration` at the **top** of
`jlab_opt_control/__init__.py` (above the TensorFlow-loading import chain) and
above `import tensorflow` in the driver — placement is load-bearing, because
embedding libjulia after TensorFlow's runtime segfaults the process. The blocks
no-op when AGS isn't installed; undo with `git checkout` of the two files.
Standalone scripts must likewise `import helpers.ags_gymnasium_registration` before
TensorFlow — Gymnasium ≥ 1.0 removed plugin auto-loading, so the import is what registers the
id (the `gymnasium.env` entry points in `pyproject.toml` only serve
Gymnasium ≤ 0.29). Or skip everything: `ags-soct-run` needs neither the SOCT
edit nor an import.

### Usage (installed)

```python
import helpers.ags_gymnasium_registration  # registers the env + starts Julia; before TF!
import gymnasium as gym

env = gym.make("AGS-Injection-v2")  # TimeLimit(1) wrapper, block-layout actions

state, info = env.reset()
print(f"State shape: {state.shape}")  # (315,)

action = env.action_space.sample()    # 96-dim, normalized [-1, 1] (x50 A)
next_state, reward, terminated, truncated, info = env.step(action)
print(f"Reward: {reward}")            # zero action ~40; good play 95-100
print(f"Terminated: {terminated}")    # True (single-step optimization)
```

### Usage (direct class, from the repo)

```python
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers.soct_integration import configure_julia
configure_julia()  # pins Julia 1.12 for juliacall — before juliacall is imported

from ags_env import AGSEnv

# h_tune / v_tune fixed during episodes but configurable;
# misalign_sigma = MAIN-MAGNET misalignment sigma (m), drawn ONCE at
# construction over the six mm_* groups (from the Julia RNG seeded to
# lattice_seed=20261022 -> reproducible lattice per seed).
# Default 3.4e-3 = task point 2026-10-31: hard but learnable (zero action
# ~55% survival median over draws, ~40 on 20261022; +-50 A reaches 99+; §9).
# The 1e-2 physics default is a death lattice (beam dies at C; section 7);
# 1.5e-3 is trivially survivable (archived; section 6).
env = AGSEnv(
    h_tune=0.0,
    v_tune=0.0,
)
```

`env.bpm_names` / `env.control_names` give the sorted names (73 / 96).

### Multi-turn ("multipass") variant: `AGSMultiTurnEnv`

`AGSMultiTurnEnv` (also in `ags_env.py`, subclasses `AGSEnv`) implements
Approach 1 (Fixed-Current Multi-Turn Optimization): the same 96-dim action /
315-dim state contract, but `step()` tracks ONE injected bunch through
`n_turns` consecutive AGS revolutions with that step's corrector currents
held fixed for all of them, instead of a single ring pass. It is registered
under its own Gymnasium id, `AGS-Injection-MultiTurn-v2` (and in SOCT's env
registry via `register_env()`), separate from `AGSEnv`'s `AGS-Injection-v2`:

```python
import helpers.ags_gymnasium_registration  # registers both ids + starts Julia
import gymnasium as gym

env = gym.make("AGS-Injection-MultiTurn-v2", n_turns=50)
state, info = env.reset()
action = env.action_space.sample()
next_state, reward, terminated, truncated, info = env.step(action)

print(info["multiturn_objective"])  # mean turn survival in [0, 1]
print(info["turn_survival"])        # ndarray (n_turns,)
```

Or construct it directly from the repo, bypassing `gym.make`:

```python
from ags_env import AGSMultiTurnEnv

env = AGSMultiTurnEnv(n_turns=50)  # or override per call: env.step(action, n_turns=...)
```

`reward` is `100 * multiturn_objective` (same ~[0, 100] scale as `AGSEnv`,
but only approaching 100 if the beam survives every one of the `n_turns`
revolutions). See the class docstring in `ags_env.py` for the full `info`
dict contract (`turn_reward`, `bpm_S`/`bpm_Dx`/`bpm_Dy`, `n_turns`).

### Environment Specification

- **State space** (315 dimensions):
  - 73 BPM observables × 3 (S, Dx, Dy) = 219 values
  - 48 I_dhc current values
  - 48 I_dvc current values

- **Action space** (96 dimensions):
  - 48 I_dhc currents, then 48 I_dvc currents, normalized [-1, 1] and
    scaled by `ACTION_BOUND` (+-50 A default) inside `step()`;
    `norm_action=False` -> raw ampere box (+-ACTION_BOUND)

- **Objective / reward**: MAX OUT the BPM signal S (survived bunch intensity)
  along the whole line:
  `reward = 100 x mean(S/s_full) + 0.1 x (1 - min(RMS/rms_ref, 3))` in [0, 100].
  Primary term is survival (losing beam can never raise the reward); the
  small centering term only breaks full-survival plateau ties. `s_full` and
  `rms_ref` are measured on the constructed lattice. The legacy
  `-1000 x RMS(Dx,Dy)` centroid objective is superseded (it scored total
  beam loss ~0, above every live state); it remains computable from the
  state vector (Dx, Dy are observed).

- **Episode**: Single-step optimization — agent sets controls once, observes
  outcome, receives reward, and episode terminates.

### Testing

Run the test suite:

```bash
python helpers/test_env.py
```

## Julia Usage

To simulate one pass of a beam with 1000 macroparticles:
```
julia>  measure_observables!(
           beam,
           ags,
           pue,
           verbose = true
        )
```
