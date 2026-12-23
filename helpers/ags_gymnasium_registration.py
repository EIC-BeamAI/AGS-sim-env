"""Gymnasium registration for the AGS injection environment.

Usage (after `pip install -e AGS-sim-env`):

    import ags_gymnasium_registration   # registers AGS-Injection-v2 + starts Julia
    import gymnasium as gym
    env = gym.make("AGS-Injection-v2")

IMPORTANT: import this module BEFORE importing TensorFlow. It eagerly imports
juliacall (via ags_env); libjulia loaded after TensorFlow's runtime segfaults
(observed exit 139 with TF 2.21). For SOCT training runs, prefer
`helpers/soct_launcher.py` / `ags-soct-run`, which handle the import order for you.
"""
import sys

if "tensorflow" in sys.modules and "juliacall" not in sys.modules:
    raise RuntimeError(
        "ags_gymnasium_registration: TensorFlow is already imported and Julia is "
        "not loaded — embedding libjulia after TF's runtime segfaults. Import this "
        "before TensorFlow (SOCT does this via the ags-install-soct hooks), or "
        "launch via `ags-soct-run`, which handles the ordering for you."
    )

import gymnasium as gym

from helpers.soct_integration import configure_julia

configure_julia()  # must precede juliacall import

import ags_env  # noqa: E402  (imports juliacall; must precede TensorFlow)

# v2: S-max survival reward + 3.4e-3 / +-50 A task point + normalized
# actions (study doc section 9, 2026-10-31). The pre-2026-10-21 ID
# AGS-Injection-v0 carried the legacy -1000*RMS centering reward; old v0
# run logs refer to that objective and are NOT comparable to v2 runs, so
# no v0 alias is registered.
if "AGS-Injection-v2" not in gym.envs.registry:
    gym.register(
        id="AGS-Injection-v2",
        entry_point=ags_env.AGSEnv,
        max_episode_steps=1,  # single-step optimization task
    )

# Multi-turn ("multipass") variant: Approach 1 fixed-current multi-turn
# optimization (AGSMultiTurnEnv, ags_env.py) -- same 96-dim action /
# 315-dim state contract as AGSEnv, but step() tracks ONE injected bunch
# through DEFAULT_N_TURNS consecutive revolutions (override via the
# n_turns= kwarg here or AGS_N_TURNS env var) with that step's currents
# held fixed throughout, rather than a single ring pass. Separate id from
# AGS-Injection-v2 because step()'s reward/info semantics differ (see the
# AGSMultiTurnEnv docstring).
if "AGS-Injection-MultiTurn-v2" not in gym.envs.registry:
    gym.register(
        id="AGS-Injection-MultiTurn-v2",
        entry_point=ags_env.AGSMultiTurnEnv,
        max_episode_steps=1,  # still single-step: one n_turns rollout per step
    )
