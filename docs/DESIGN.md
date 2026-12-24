# DiffuseDrive design

## Data

One sample is a scene in the frame of one agent: positions minus that agent's last observed position, rotated by its
heading. `val_center: focal` uses the benchmark's target agent, `av` the recording vehicle. Training alternates between
the two, so that one model serves forecasting and planning. Each agent has 50 observed steps (5 s) of position, heading
and speed; the target is 60 future steps (6 s).

Steps without a detection are masked everywhere: in the encoder, in the loss and in the metrics.

## Diffusion

The model denoises the futures of all agents in a scene together. Futures are expressed relative to each agent's last
position and divided by 10 m, so that they have roughly unit scale.

```
x_t  = sqrt(a_t) * x_0 + sqrt(1 - a_t) * eps      cosine schedule, 1,000 steps
loss = || eps - eps_theta(x_t, t, scene, agents) ||^2 over the valid steps
```

The denoiser is a transformer over (agent, time step) tokens. The scene and the noise level enter through FiLM layers,
each agent's context is added to its tokens. So is an embedding of the time step within the
future; without it (`--no-time-position`) the model cannot tell the first second from the last.

Sampling uses DDIM (`eta = 0`) or DDPM (`eta = 1`) on a subset of the steps. It starts at 98% of the schedule, because
at the last level the signal is almost zero and estimating `x_0` divides by it.

## Baselines

- Constant velocity: last observed speed and heading.
- Behaviour cloning: the same encoder with one regressed future.
- Mixture: the same encoder with six heads. Only the head closest to the recording is trained in each scene.

## Planner

The planner samples six joint futures and scores the first second of the ego's part:

```
cost = 10 * collision + 1 * distance to goal + 0.1 * jerk + 5 * outside the map window
```

It compares the ego with the other agents of the same sample. Without a goal the distance term is zero.

## Closed-loop simulation

`plan/simulate.py` starts the ego where the recording vehicle was and lets the planner drive it for six seconds, with a
new plan every 0.5 s that is followed exactly. The other agents replay the recording and never react, so an ego that
slows down can be hit from behind; collisions are therefore also counted without those. Argoverse 2 gives no box sizes,
so nominal sizes per agent type are used.
