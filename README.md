# DiffuseDrive

DiffuseDrive predicts how the cars, cyclists and pedestrians around a self-driving car will move, with a diffusion
model that generates the futures of all of them together. A planner picks one of the generated futures to drive. It is
trained and tested on recorded traffic from Argoverse 2, against three simpler methods.

Trained and measured on one NVIDIA A40 with PyTorch. The tests run on a CPU.

![CI](https://github.com/AbhiramCommits/DiffuseDrive/actions/workflows/ci.yml/badge.svg)

**The diffusion model loses to the simpler mixture model on every accuracy metric, and it drives worse than the simple
planners.**

## Results

40,000 training scenes (a fifth of the training split), 5,000 validation scenes. Each model sees 5 seconds and predicts
the next 6. All files are in [`results/av2`](results/av2).

### Forecasting

For the benchmark's target agent, best of K guesses. "Miss" means that no guess ends within 2 m of the truth.

| Model | K | parameters | minADE (m) | minFDE (m) | miss rate | scenes/s |
|---|---:|---:|---:|---:|---:|---:|
| Constant velocity | 1 | 0 | 4.65 | 12.07 | 0.861 | |
| Behaviour cloning | 1 | 4.5 M | 3.41 | 8.45 | 0.822 | 1,551 |
| Diffusion, 10 steps | 1 | 8.5 M | 5.74 | 14.36 | 0.910 | 41 |
| **Mixture, six heads** | 6 | 5.5 M | **2.12** | **4.69** | **0.616** | 1,827 |
| Diffusion, 5 steps | 6 | 8.5 M | 3.31 | 7.55 | 0.705 | 13.8 |
| Diffusion, 10 steps | 6 | 8.5 M | 3.21 | 7.22 | 0.707 | 6.9 |
| Diffusion, 50 steps | 6 | 8.5 M | 3.14 | 6.98 | 0.729 | 1.4 |
| Diffusion without time position, 10 steps | 6 | 8.5 M | 12.68 | 13.39 | 0.833 | 6.9 |

The last row is the model as I had first written it. Its denoiser was never told which future point is which, so it
cannot put the points in order: the average error is almost as large as the error at the end.

95% intervals from resampling the scenes are in the files; for minFDE they are about ±0.2 m.

Published baselines on the Argoverse 2 test split, trained on all of the training data
([paper](https://arxiv.org/abs/2301.00493), table 5): an LSTM with K=1 reaches minFDE 8.28 and miss rate 0.85; with K=6,
nearest neighbour reaches 4.94 and 0.60, and WIMP 2.90 and 0.42. So behaviour cloning is close to the LSTM, and the
mixture model is close to nearest neighbour and far behind WIMP.

Best guess for the whole scene, averaged over all its agents. "Too close" is the share of time steps in which the
centres of two agents are within 1 m of each other:

| Model | K | joint minADE (m) | joint minFDE (m) | too close |
|---|---:|---:|---:|---:|
| Constant velocity | 1 | 2.45 | 6.15 | 2.9% |
| Behaviour cloning | 1 | 1.87 | 4.49 | 1.7% |
| Mixture | 6 | **1.48** | **3.36** | 1.9% |
| Diffusion, 10 steps | 6 | 2.69 | 6.07 | 2.5% |
| Recording | | | | 1.7% |

Generating all agents together is meant to keep them apart. It did not: the diffusion model's agents get too close more
often than those of the other learned models.

### Driving

500 validation scenes, 6 seconds each, a new plan every 0.5 s. The other agents replay the recording and do not react.

| Planner | collision | without being hit from behind | off the road | distance driven (m) | jerk (m/s³) |
|---|---:|---:|---:|---:|---:|
| The recorded driver | 0.4% | 0.2% | 0.2% | 32.8 | 6.3 |
| Constant velocity | 17.0% | 9.2% | 5.2% | 33.3 | 0.8 |
| Behaviour cloning | 16.2% | 6.0% | 4.6% | 27.6 | 19.3 |
| Diffusion | 25.0% | 7.6% | 4.6% | 20.6 | 58.4 |
| Diffusion, told where the recording ends | 12.6% | 9.8% | 6.4% | 32.0 | 88.5 |

The diffusion planner drives a third less far than the recorded driver, and most of its collisions are replayed cars
that run into it. Its jerk is far above what a passenger would accept. The last row uses the recorded endpoint as its
goal, which a real car would not have.

## How it works

[`docs/DESIGN.md`](docs/DESIGN.md) describes the data, the model, the planner's costs and the simulator.

```
scene -> polylines + agent histories -> attention encoder -> denoiser over (agent, time) -> K joint futures -> planner
```

## Validated and not validated

- Validated: the loader, metrics, masks, sampler and simulator with 40 tests, and all numbers above on held-out scenes.
- Not validated: the Waymo loader and training on several GPUs were not run.
- Not working: `rl/reward_finetune.py` only has a placeholder loss, so there is no reward fine-tuning.

## How to run

```bash
pip install -e ".[dev]" && pytest -q
python scripts/prepare_av2.py --split train --limit 40000      # streams the public archive, keeps small .npz files
python scripts/prepare_av2.py --split val --limit 5000

C=configs/av2_gpu.yaml
python -m diffusedrive.train.cli --config $C --model diffusion --out runs/diffusion
python -m diffusedrive.eval.cli --config $C --model diffusion --steps 10 \
  --ckpt runs/diffusion/ckpt_best.pt --out results/av2/diffusion.json
python -m diffusedrive.plan.simulate --config $C --planner diffusion \
  --ckpt runs/diffusion/ckpt_best.pt --out results/av2/closed_loop_diffusion.json
```

Behaviour cloning and the mixture model train in 23 minutes each on the A40, the diffusion model in 106. A small run on
generated scenes needs no download: `make train-small`.

## Limitations

- One training run per model with the same 16 epochs. The diffusion model may need more; its validation loss was still
  lowest at the last epoch.
- A fifth of the training data, so the comparison with published numbers favours the published models.
- Other agents do not react in the simulator, box sizes are assumed, and each scene lasts only 6 seconds.
- The planner looks one second ahead.
- Argoverse 2 is licensed for non-commercial use. No data or trained weights are included.

## What I learned

- My first numbers (minADE 0.52, 5% collisions) came from scenes my own code generated. On recorded traffic the same
  idea is six times worse and loses to a simpler model.
- A diffusion model is not good at being right on average. Its six guesses come from chance, while the mixture model is
  trained so that one of its six is close. The metric rewards exactly that.
- A missing input can hide. Without the position in time, the training loss still fell and nothing crashed, but the average
  error was four times larger. The sign was that the average error was as large as the final one.
- More denoising steps cost ten times more and gained 0.6 m of 7.5 m.
- A slow planner looks unsafe when the other cars are replayed, because they drive into it. I had to count those
  collisions separately to see it.

MIT license.
