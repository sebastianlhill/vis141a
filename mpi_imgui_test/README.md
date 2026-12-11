# MPI + ImGui + shader wall test

Minimal, self-contained test project for:

- multiple GLFW windows created by MPI ranks,
- a global vertex/fragment shader pattern split across windows,
- an offscreen scene FBO plus a post-process shader per window,
- MPI broadcast of a frame counter and control values,
- one ImGui panel per window.

It does not use the token renderer, ggml, the model, or `resid_l8.bin`.

## Build

```bash
make -j
```

## Run

```bash
./run.sh
```

Defaults to 4 processes and 480x270 tiles. Override with:

```bash
NP=4 TILE_W=640 TILE_H=360 ./run.sh
NP=1 TILE_W=640 TILE_H=360 ./run.sh
```

All ranks are display ranks. Window titles are:

```text
mpi-test rank 0 [0,0]
mpi-test rank 1 [1,0]
mpi-test rank 2 [0,1]
mpi-test rank 3 [1,1]
```

On Wayland, `glfwSetWindowPos` is ignored; use KWin/Sway rules to place the windows by title.

## What to look for

- **Shader/tile test:** the checkerboard and 100 px grid should line up continuously across window boundaries.
- **Post-process test:** rank 0 can toggle `Invert post` and change `Chromatic offset`; every window should update.
- **MPI test:** `MPI frame` should be identical in all windows and increase together.
- **ImGui test:** each window has its own panel with rank, tile, offset, global size and FPS.
