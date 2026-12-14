# Box pushing with a small car (MuJoCo + PPO)

A 500 g hobby-size car learns, in simulation, to push a 15 cm carton into a
30 cm square zone and leave it at rest there. The environment is a
Gymnasium/MuJoCo task (`box_push.py`). Policies are trained with PPO from
Stable-Baselines3 on the car's pose, its speeds and a 32-ray lidar scan.

**Status, Dec 14, 2026:** the best training recipe succeeds on 73% of the 20
fixed test starts (mean of five seeds, worst seed 35%). The model chosen for
the real car succeeds on 81% of 100 new random starts, and on 79–82% with up
to 30 ms of control delay, action noise or a heavier box. It has not yet run
on the real car.

## Results

All numbers are success rates in percent, with deterministic actions. A start
succeeds when the whole box ends inside the zone and stays there, nearly still,
for 0.5 s, within 15 s. A five-seed set passes when no seed is below 20% and
the median is at least 50%.

### By seed and control delay

Each cell covers the 20 fixed test starts: the box 0.35 m before the target, the car
behind it offset −44 to 44 mm sideways and turned −0.25 to 0.25 rad. A 10 ms
delay applies every action one control step late.

| Model set | Control delay | Seed 10 | Seed 11 | Seed 12 | Seed 13 | Seed 14 | Mean | Median | Worst | Passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Run 26, 3M steps | 0 ms | 65 | 30 | 70 | 60 | 70 | 59 | 65 | 30 | yes |
|  | 10 ms | 75 | 0 | 75 | 65 | 80 | 59 | 75 | 0 | no |
|  | 20 ms | 10 | 0 | 30 | 60 | 30 | 26 | 30 | 0 | no |
|  | 30 ms | 0 | 10 | 5 | 25 | 20 | 12 | 10 | 0 | no |
| Low-noise fine-tune, 6M | 0 ms | 90 | 35 | 90 | 75 | 75 | 73 | 75 | 35 | yes |
|  | 10 ms | 70 | 0 | 80 | 80 | 75 | 61 | 75 | 0 | no |
|  | 20 ms | 20 | 0 | 90 | 90 | 65 | 53 | 65 | 0 | no |
|  | 30 ms | 0 | 10 | 85 | 60 | 25 | 36 | 25 | 0 | no |
| 20 ms delay fine-tune, 8M | 0 ms | 90 | 25 | 90 | 75 | 75 | 71 | 75 | 25 | yes |
|  | 10 ms | 85 | 0 | 90 | 80 | 70 | 65 | 80 | 0 | no |
|  | 20 ms | 70 | 0 | 90 | 80 | 65 | 61 | 70 | 0 | no |
|  | 30 ms | 25 | 20 | 90 | 65 | 25 | 45 | 25 | 20 | no |

- Fine-tuning with less action noise (3M to 6M) raised the mean at every
  delay, most at 20 and 30 ms (26 to 53%, 12 to 36%).
- Training with a 20 ms delay (6M to 8M) added 4–9 points at 10–30 ms, mostly
  through seed 10 (20 to 70% at 20 ms). Seed 11 scored 0% at all 11
  validations during that training, and at most 2 of its 1,338 training
  episodes succeeded. With nothing to learn from, it got worse without a delay
  too.
- Seed 12 holds 80–90% at every delay from the 6M stage on. No set passes with
  a delay: seed 11 scores 0% at 10 and 20 ms, and at 30 ms the median falls to
  25% or less.

### Other checks of the same models

| Model set | Check | Seed 10 | Seed 11 | Seed 12 | Seed 13 | Seed 14 | Mean | Median | Worst | Passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Run 26, 3M steps | 100 random starts | 63 | 20 | 70 | 50 | 61 | 52.8 | 61 | 20 | yes |
|  | Action noise 0.05 | 65 | 5 | 55 | 60 | 60 | 49 | 60 | 5 | no |
|  | Box mass ×1.5, friction ×0.7 | 55 | 10 | 80 | 60 | 50 | 51 | 55 | 10 | no |
| Low-noise fine-tune, 6M | 100 random starts | 81 | 40 | 81 | 71 | 77 | 70 | 77 | 40 | yes |
|  | Action noise 0.05 | 90 | 25 | 90 | 80 | 75 | 72 | 80 | 25 | yes |
|  | Box mass ×1.5, friction ×0.7 | 85 | 25 | 90 | 85 | 70 | 71 | 85 | 25 | yes |
| 20 ms delay fine-tune, 8M | 100 random starts | 79 | 24 | 80 | 71 | 72 | 65.2 | 72 | 24 | yes |
|  | Action noise 0.05 | 85 | 5 | 80 | 80 | 75 | 65 | 80 | 5 | no |
|  | Box mass ×1.5, friction ×0.7 | 80 | 10 | 90 | 80 | 65 | 65 | 80 | 10 | no |

Random starts come from the training range (reset seeds from 3,000,000), the
same 100 for every model. The other two checks use the 20 fixed starts.

### The model for the real car

Seed 12's four candidates, each on the same 100 new random starts (reset seeds
from 5,000,000, used by no training, validation or earlier test). The noise
check draws the same noise for every candidate.

| Seed 12 model | File | No delay | 10 ms | 20 ms | 30 ms | Action noise 0.05 | Box mass ×1.5, friction ×0.7 | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low-noise fine-tune, final (6M) | `models/box_push_ft26_low6_seed_12.zip` | 82 | 82 | 81 | 73 | 81 | 79 | 73 |
| Low-noise fine-tune, best checkpoint (4.8M) | `models/box_push_ft26_low6_seed_12_best.zip` | 84 | 83 | 82 | 55 | 84 | 83 | 55 |
| Delay fine-tune, final (8M) | `models/box_push_ft26_delay_seed_12.zip` | 80 | 80 | 80 | 79 | 76 | 78 | 76 |
| **Delay fine-tune, best checkpoint (7.2M)** | `models/box_push_ft26_delay_seed_12_best.zip` | 81 | 82 | 81 | 79 | 82 | 82 | **79** |

The rule, set before the test, picks the highest worst score:
**`models/box_push_ft26_delay_seed_12_best.zip`**, with the 6M final model as
the backup. On 100 starts each figure is good to about ±8 points (95%
interval). Start by start over all six checks, the pick succeeded where the 8M
final model failed 15 times, and the reverse happened once (p = 0.001). At
30 ms it beat the 4.8M checkpoint 29 to 5. Its 25-to-16 edge over the 6M final
model could be chance (p = 0.21). Delays above 30 ms are untested.

## The task

| | |
| --- | --- |
| Car | 500 g, 180 × 140 × 89 mm, 66 mm wheels; four driven wheels and steering up to ±0.55 rad |
| Box | 15 × 15 × 10 cm carton, 0.3 kg, sliding friction 0.35 on the floor; it starts to slide at about 15% throttle |
| Zone | 0.30 m square centred at x = 0.66 m, y = 0 |
| Success | The whole box footprint in the zone, the box under control and moving at most 0.011 m/s, for 50 control steps (0.5 s) |
| Timing | 100 control steps per second (2 ms physics step); an episode ends after 1,500 steps (15 s) |
| Training starts | Box 0.09–0.50 m before the target and up to 0.10 m to the side; car touching it from behind, up to 55 mm off-centre |
| Actions | Throttle and steering, each in [−1, 1] |

The policy sees 42 numbers:

| Index | Input |
| --- | --- |
| 0–1 | Car position x, y (m), arena frame |
| 2–3 | Sine and cosine of the car's heading |
| 4–6 | Forward and sideways speed (m/s) and yaw rate (rad/s), car frame |
| 7–38 | Lidar: 32 ranges (m), one every 11.25°, starting straight behind the car and turning anticlockwise; capped at 1 m, mounted 84.5 mm above the ground |
| 39–40 | Target x, y (m): 0.66, 0 |
| 41 | Fraction of the episode left; 0 for every model here (`--hide-time-left`) |

The training reward is paid per control step. The box is under control while
it is less than 25 mm above its resting height and no faster than 0.11 m/s. A
push means the bumper touched the box within the last 0.25 s.

- +22.7 per metre the box moves toward the target during a push under control.
  While the box is under control, moving it away is charged at the same rate,
  pushing or not.
- +22.7 per metre the box's sideways offset from the target shrinks during a
  push under control. Growth is charged at the same rate at any time.
- −0.01 every step, −0.05 while the box is not under control, and a charge
  for car speed above 0.22 m/s.
- +10 on success. If the car stays more than 0.2 m beyond touching distance
  from the box for 1 s, the episode ends with −10.

The spec's overshoot penalty is off for these models
(`--target-overshoot-penalty 0`).

`BOX_PUSH_SPEC.md` has the full details: physics, reward, curriculum, every
option and the earlier experiments.

## Setup

Tested on Windows 11 with Python 3.11.9, mujoco 3.16.0, gymnasium 1.4.0,
stable-baselines3 2.9.0, torch 2.10.0, numpy 2.4.2 and tensorboard 2.21.0.

```powershell
pip install mujoco gymnasium "stable-baselines3[extra]" tensorboard
python check_box_push.py   # environment smoke checks
```

## Quick start

Watch the chosen model on one of the 20 fixed starts (`--start-id` 0–19):

```powershell
python watch_box_push.py --model models\box_push_ft26_delay_seed_12_best.zip --hide-time-left --start-id 0
```

Run it from Python on a random training start:

```python
from stable_baselines3 import PPO
from box_push import BoxPushSettings, make_environment

model = PPO.load("models/box_push_ft26_delay_seed_12_best.zip", device="cpu")
env = make_environment(BoxPushSettings(stage="randomized", observe_time_left=False))
obs, info = env.reset(seed=0)
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(info["success"], info["time"])
```

On the real car, build the same 42 inputs from its sensors and apply the two
actions 100 times a second. Position and heading are in a frame where the
zone's centre is (0.66, 0) and the box is pushed toward +x. The car therefore
needs a localization source, such as an overhead tracking camera.

## How the models were trained

Seeds 10–14 each go through four stages, one seed at a time. Every stage uses
these flags:

```text
--curriculum widening --leave-box-distance 0.2 --leave-box-time 1.0 --leave-box-penalty 10
--hide-time-left --target-overshoot-penalty 0 --alignment-reward-scale 22.7
--validate-every 200000 --validation-starts 40
```

| Stage | Steps | Starts from | Run name | Added flags |
| --- | --- | --- | --- | --- |
| Run 26 | 0 to 3M | scratch | `box_push_run26_align_seeds10to14` | none |
| Low-noise fine-tune | 3M to 4M | run 26's 3M checkpoint | `box_push_ft26_low` | `--throttle-noise-cap 0.05 --steer-noise-cap 0.05`, both from 3,000,000 steps |
| Low-noise continuation | 4M to 6M | the 4M checkpoint | `box_push_ft26_low6` | the same caps from 4,000,000 |
| Delay fine-tune | 6M to 8M | the 6M checkpoint | `box_push_ft26_delay` | `--latency-steps 2`, the caps from 6,000,000 |

With `--log-dir runs\<name>` and `--output models\<name>_seed_N.zip`, a run keeps
its logs, checkpoints and validation history in `runs\<name>\seed_N`. It saves
the final model at the output path, with the best validation checkpoint
(`_best.zip`) and the run's settings (`_config.json`) beside it.

Each fine-tune resumes a checkpoint with `--resume-from`, the same `--seed` and
`--timesteps` set to the stage's end. Copying the source run's
`curriculum.json` into the new run folder keeps the curriculum log continuous.
Past 1.5M steps the start range is at full width either way. The learning rate
falls linearly from 3e-4 at step 0 to 0 at `--timesteps`, so each fine-tune
starts low: 7.5e-5 at 3M, 1e-4 at 4M and 7.5e-5 at 6M. The last stage for seed
12:

```powershell
$s = 12
New-Item -ItemType Directory -Force runs\box_push_ft26_delay\seed_$s | Out-Null
Copy-Item runs\box_push_ft26_low6\seed_$s\curriculum.json runs\box_push_ft26_delay\seed_$s\
python train_box_push.py --seed $s --timesteps 8000000 `
  --resume-from runs\box_push_ft26_low6\seed_$s\checkpoints\box_push_ft26_low6_seed_${s}_6000000_steps.zip `
  --curriculum widening --leave-box-distance 0.2 --leave-box-time 1.0 --leave-box-penalty 10 `
  --hide-time-left --target-overshoot-penalty 0 --alignment-reward-scale 22.7 `
  --validate-every 200000 --validation-starts 40 `
  --latency-steps 2 --throttle-noise-cap 0.05 --throttle-noise-cap-from-steps 6000000 `
  --steer-noise-cap 0.05 --steer-noise-cap-from-steps 6000000 `
  --log-dir runs\box_push_ft26_delay --output models\box_push_ft26_delay_seed_$s.zip
```

PPO runs 8 environments with 1,024 steps each per update, batches of 256,
10 epochs, gamma 0.999 and an entropy bonus of 0.005. On the 8-core laptop used
here, a million steps took 10 to 20 minutes per seed.

## Evaluation

`evaluate_box_push.py` needs at least five models and records the training
budget with `--tuning-runs` and `--tuning-timesteps`. Give it the same
`--hide-time-left --target-overshoot-penalty 0` as training. For example, the
6M models with a 20 ms delay:

```powershell
$m = 10..14 | ForEach-Object { "models\box_push_ft26_low6_seed_$_.zip" }
python evaluate_box_push.py --models $m --tuning-runs 5 --tuning-timesteps 6000000 `
  --hide-time-left --target-overshoot-penalty 0 `
  --variant latency --latency-steps 2 --output results\box_push_ft26_low6_5seeds_latency.json
```

| Condition | Flags |
| --- | --- |
| 20 fixed starts | `--variant nominal` |
| 100 random starts | `--variant nominal --random-starts 100` |
| Control delay of N × 10 ms | `--variant latency --latency-steps N` |
| Action noise | `--variant noise --noise-std 0.05` |
| Heavier box, lower friction | `--variant mismatch --box-mass-scale 1.5 --friction-scale 0.7` |

Each evaluation writes a JSON file (summary, each seed, every episode), a CSV of
the episodes and, for the fixed starts, an SVG heat map. The tables above come
from `results\<run name>_5seeds_<check>.json`: `nominal`, `latency1`, `latency`
(20 ms), `latency3`, `random100`, `noise` and `mismatch`. The seed 12 comparison
is in `results\box_push_seed12_candidates_<condition>.json`. It was made with a
one-off script, not in the repository, that calls
`evaluate_box_push.evaluate_model` directly, because the command line needs five
models. On the fixed starts that script reproduces the command line's episodes
exactly.

## Repository layout

| Path | Contents |
| --- | --- |
| `box_push.py` | The environment: `BoxPushEnv`, `BoxPushSettings` and the `ActionLatency` and `ActionNoise` wrappers |
| `box_push.xml` | MuJoCo model of the car, box and arena |
| `train_box_push.py` | PPO training: start curriculum, leave cut, validation, noise caps, resuming |
| `evaluate_box_push.py` | Five-seed evaluation on fixed or random starts, with delay, noise or physics changes |
| `watch_box_push.py` | MuJoCo viewer for a trained model |
| `check_box_push.py` | Environment smoke checks |
| `box_push_policy.py` | Policies for `--hide-time-from-actor`; the models above don't use it, but training imports it |
| `BOX_PUSH_SPEC.md` | Full specification and earlier experiments |
| `models\`, `results\`, `runs\` | Trained models and configs, evaluation outputs, training logs |

## Limitations

- Results depend on the seed. Seed 11 scores 25–35% without a delay and 0%
  with a 10 or 20 ms delay, so the five-seed recipe passes only without a
  delay.
- Success without a delay has levelled off at about 73% across seeds. The 6M
  models were replayed on all 120 test starts per seed. 166 of their 177 misses
  leave the box short of the zone or beside it. In 119 of those the car is
  still pressing on the box at about 11–14% throttle, just under the roughly
  15% needed to slide it.
- The motors, steering servo, wheelbase and wheel spacing in the model are
  estimates for a hobby car of this size. Measure the real car's top speed,
  turning radius and control delay before relying on the simulator.
