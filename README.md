# go2_playground

A keyboard- and mouse-driven MuJoCo simulation of the Unitree Go2 quadruped: an
open-loop trot controller plus a few scripted tricks (jump, handshake, lie
down, leg stand), all in [main.py](main.py). A separate on-screen Tk panel
(draggable move/turn sticks, trick buttons, live state readout) mirrors the
keyboard controls so you can drive the robot with either.

![Go2 simulation screenshot](simulation_screenshot.png)

## Requirements

- Python **>= 3.14** (pinned in [pyproject.toml](pyproject.toml) / [uv.lock](uv.lock))
- [uv](https://docs.astral.sh/uv/) (recommended) — or `pip`, if you'd rather manage the venv yourself
- Tk support for your Python install (`tkinter` is stdlib but needs the
  underlying Tk library present — e.g. `sudo apt install python3-tk` on
  Debian/Ubuntu; the standard python.org / Windows / Homebrew builds already
  include it)
- The [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  assets, cloned next to `main.py` (see below) — `main.py` loads the model
  from `mujoco_menagerie/unitree_go2/scene.xml`

## Setup

1. Clone the robot assets alongside `main.py`:

   ```bash
   git clone https://github.com/google-deepmind/mujoco_menagerie.git
   ```

   This repo was last verified against menagerie commit `71f066a`
   (2026-07-04). `main.py` reads `mujoco_menagerie/unitree_go2/scene.xml`
   directly, so the folder must sit next to `main.py`, not somewhere else.

2. Install dependencies with uv (creates `.venv` and installs the exact
   versions recorded in `uv.lock`, for a reproducible environment):

   ```bash
   uv sync
   ```

   Without uv, the only direct dependency is `mujoco` (which pulls in
   `numpy` transitively):

   ```bash
   pip install "mujoco>=3.10.0"
   ```

## Running

```bash
uv run main.py
```

(or `python main.py` if you installed with `pip` into an active venv).

This opens the MuJoCo viewer plus a separate "Go2 control" Tk window.

## Controls

Click the viewer window first so it has keyboard focus.

| Key | Action |
| --- | --- |
| `UP` / `DOWN` | forward / backward |
| `LEFT` / `RIGHT` | strafe left / right |
| `Q` / `E` | rotate left / right |
| `J` | jump |
| `H` | handshake (offer the front-right paw) |
| `L` | lie down / stand back up (toggle) |
| `T` | leg stand / drop back to all fours (toggle) |
| `R` | reset simulation |
| `SPACE` | stop (zero all commands) |

Each press nudges the command; press repeatedly to go faster. Arrow keys are
used instead of WASD because WASD is reserved by the MuJoCo viewer itself
(e.g. toggling the grid).

The "Go2 control" window offers the same functionality with the mouse: a MOVE
stick (vx/vy), a TURN stick (wz) — both spring back to center on release —
plus Jump/Handshake/Lie Down/Leg Stand/Stop/Reset buttons and a live
vx/vy/wz/state readout.

## Reproducibility notes

- `uv.lock` pins exact versions (including transitive deps like `numpy`,
  `glfw`, `absl-py`, `etils`) for `requires-python >= 3.14` — use `uv sync`
  rather than a bare `pip install` if you need byte-for-byte reproducible
  dependency resolution.
- The physics/robot model itself is **not** vendored in this repo; it comes
  from whatever commit of `mujoco_menagerie` you clone, so pin/record that
  commit if you need fully reproducible simulation behavior.
