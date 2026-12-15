# Box pushing with a small car (MuJoCo, imitation and PPO)

A 500 g hobby-size car learns, in simulation, to push a 15 cm carton into a
30 cm square zone and leave it at rest there. The environment is a
Gymnasium/MuJoCo task (`box_push.py`). The policies see the car's pose, its
speeds and a 32-ray lidar scan. The best ones learn by imitating a scripted
driver that reads the box's true position (teacher–student). Earlier ones were
trained with PPO from Stable-Baselines3 on a shaped reward.

**Status, Dec 15, 2026:** PPO with a shaped reward levelled off at about 73%
success across five seeds (10% or less with 50 ms of control delay), mainly
because its cars never learned to back off and re-centre on the box. A policy
that sees only the car's own inputs, taught to imitate a scripted driver that
does back off (teacher–student with DAgger), solves 98.7–99.5% of 1,000 new
starts on each of five seeds, with no reward and about 8 minutes of training
per seed. In simulation the students also solve every fixed start with action
noise, with a heavier box and at every delay tested up to 100 ms, so the next
step is to try one, such as seed 14's, on the real car.

## Results

All numbers are success rates in percent, with deterministic actions. A start
succeeds when the whole box ends inside the zone and stays there, nearly still,
for 0.5 s, within 15 s. The 20 fixed test starts put the box 0.35 m before the
target and the car behind it, offset −44 to 44 mm sideways and turned −0.25 to
0.25 rad. Random starts come from the training range, the same ones for every
model. A 10 ms delay applies every action one control step late. A five-seed
set passes when no seed is below 20% and the median is at least 50%.

### Teacher–student models against PPO

Each set holds five models, seeds 10–14; the table gives their mean.

| Check | Teacher–student | PPO, low-noise fine-tune (6M) | PPO, 20 ms delay fine-tune (8M) |
| --- | ---: | ---: | ---: |
| 20 fixed starts | 100 | 73 | 71 |
| 20 fixed starts, worst seed | 100 | 35 | 25 |
| 20 fixed starts, 20 ms delay | 100 | 53 | 61 |
| 20 fixed starts, 50 ms delay | 100 | 5 | 10 |
| 20 fixed starts, 100 ms delay | 100 | 2 | 1 |
| 20 fixed starts, action noise 0.05 | 100 | 72 | 65 |
| 20 fixed starts, box mass ×1.5, friction ×0.7 | 100 | 71 | 65 |
| 100 random starts | 99.2 | 70 | 65.2 |
| Mean time of a success, 20 fixed starts (s) | 6.4 | 9.9 | 9.6 |

### Teacher–student models by seed

| Check | Seed 10 | Seed 11 | Seed 12 | Seed 13 | Seed 14 | Mean | Median | Worst | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 20 fixed starts, every delay tested from 0 to 100 ms | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | yes |
| 20 fixed starts, action noise 0.05 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | yes |
| 20 fixed starts, box mass ×1.5, friction ×0.7 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | yes |
| 100 random starts | 98 | 100 | 99 | 99 | 100 | 99.2 | 99 | 98 | yes |
| 100 random starts, 50 ms delay | 100 | 100 | 99 | 99 | 100 | 99.6 | 100 | 99 | yes |
| 100 random starts, 100 ms delay | 97 | 99 | 99 | 97 | 100 | 98.4 | 99 | 97 | yes |
| 1,000 new random starts | 98.7 | 98.9 | 99.4 | 99.5 | 99.4 | 99.2 | 99.4 | 98.7 | yes |
| 1,000 new random starts, first round only | 90.5 | 98.5 | 99.0 | 98.2 | 97.7 | 96.8 | 98.2 | 90.5 | yes |

The delays tested on the fixed starts are 0, 10, 20, 30, 40, 50, 60, 80 and
100 ms.

- The 1,000 new random starts use reset seeds from 10,000,000, which no
  training, validation or other test used. Each figure is good to within about
  1 point (95% interval). The scripted teacher solves 994 of them. The
  students' successes take a median 5.6–5.8 s, the teacher's 5.8 s.
- "First round only" is the checkpoint after the round in which only the
  teacher drives: plain imitation of its drives. The later rounds, in which the
  student drives and the teacher labels what it would have done, raise every
  seed, seed 10 the most (90.5 to 98.7%).
- The 41 misses among the 5,000 new-start episodes fall on 37 different
  starts, and only 3 starts fail on more than one seed. In 20 the car never
  backs off and never gets more than 3 cm from the box until time runs out.
  14 start with the box 9–17 cm before the target and 8–10 cm to the side. The
  other 7 start 7–10 cm to the side and 20–44 cm from the target. The teacher
  fails on 6 of the 1,000 starts, 2 of which a student also misses.
- The students were taught without a delay, yet they solve every fixed start
  at every delay tested. A success takes 7.0 s at 100 ms against 6.4 s without
  a delay. A likely reason, not yet tested: they push at a steady, low throttle
  (the teacher's 0.18–0.25) and switch between pushing and backing off only at
  the box, which leaves a late command little to spoil. The PPO cars bounce on
  the box when the throttle is late (see "Which control the delay hurts").

### The model for the real car

Seed 12's delay-trained PPO checkpoint,
`models/box_push_ft26_delay_seed_12_best.zip`, was picked for the car on
Dec 14. It succeeds on 79–82% of 100 new random starts with up to 30 ms of
delay, and on 35% at 50 ms ("Seed 12's PPO candidates" below). The students
succeed far more often, on other starts drawn the same way. Seed 14's student,
`models/box_push_student_seed_14.zip`, is the suggested replacement: 99.4% of
the 1,000 new starts, and 100% of the 100 random starts at both 50 and 100 ms.
No model has run on the real car yet.

### PPO models

Seeds 10–14 were trained in four stages (see "How the models were trained").

#### By seed and control delay

Each cell covers the 20 fixed starts.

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
|  | 40 ms | 5 | 5 | 20 | 40 | 30 | 20 | 20 | 5 | no |
|  | 50 ms | 0 | 0 | 0 | 10 | 15 | 5 | 0 | 0 | no |
|  | 60 ms | 0 | 0 | 0 | 0 | 20 | 4 | 0 | 0 | no |
|  | 80 ms | 0 | 0 | 0 | 0 | 35 | 7 | 0 | 0 | no |
|  | 100 ms | 0 | 0 | 0 | 0 | 10 | 2 | 0 | 0 | no |
| 20 ms delay fine-tune, 8M | 0 ms | 90 | 25 | 90 | 75 | 75 | 71 | 75 | 25 | yes |
|  | 10 ms | 85 | 0 | 90 | 80 | 70 | 65 | 80 | 0 | no |
|  | 20 ms | 70 | 0 | 90 | 80 | 65 | 61 | 70 | 0 | no |
|  | 30 ms | 25 | 20 | 90 | 65 | 25 | 45 | 25 | 20 | no |
|  | 40 ms | 25 | 25 | 80 | 60 | 15 | 41 | 25 | 15 | no |
|  | 50 ms | 15 | 0 | 10 | 10 | 15 | 10 | 10 | 0 | no |
|  | 60 ms | 0 | 0 | 15 | 5 | 25 | 9 | 5 | 0 | no |
|  | 80 ms | 0 | 0 | 0 | 0 | 35 | 7 | 0 | 0 | no |
|  | 100 ms | 0 | 0 | 0 | 0 | 5 | 1 | 0 | 0 | no |

- Fine-tuning with less action noise (3M to 6M) raised the mean at every
  delay, most at 20 and 30 ms (26 to 53%, 12 to 36%). Run 26 was not tested
  above 30 ms.
- Training with a 20 ms delay (6M to 8M) added 4–9 points at 10–30 ms, mostly
  through seed 10 (20 to 70% at 20 ms), and 21 points at 40 ms, mostly through
  seed 12 (20 to 80%). Seed 11 scored 0% at all 11 validations during that
  training, and at most 2 of its 1,338 training episodes succeeded. With
  nothing to learn from, it got worse without a delay too.
- Seed 12 holds 80–90% at every delay up to 30 ms from the 6M stage on, and
  the delay-trained one also at 40 ms. No set passes with a delay: seed 11
  scores 0% at 10 and 20 ms, and at 30 ms the median falls to 25% or less.
- From 50 ms on, both sets average 10% or less.

#### Which control the delay hurts

Mean success (%) of the five seeds on the 20 fixed starts, with the delay on
one control or on both:

| Delay on | Low-noise fine-tune, 6M | 20 ms delay fine-tune, 8M |
| --- | ---: | ---: |
| Nothing | 73 | 71 |
| Steering only, 20 ms | 73 | 69 |
| Steering only, 30 ms | 70 | 69 |
| Throttle only, 20 ms | 49 | 53 |
| Throttle only, 30 ms | 44 | 47 |
| Both, 20 ms | 53 | 61 |
| Both, 30 ms | 36 | 45 |

A late throttle causes nearly all of the loss; a late steering command costs
at most 3 points. With the throttle late, the car bounces on the box: at 20 ms
it loses contact for 0.1 s or more about 10 times an episode, against under
once without a delay. The box slides sideways along the bumper, the steering
swings to catch it, and the box ends beside the zone. Every seed fails this
way at its own delay: among the 6M models, seeds 10, 11 and 14 start bouncing
at 10 ms and seeds 12 and 13 at 40 ms.

#### Other checks of the same models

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

#### Seed 12's PPO candidates for the real car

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
model could be chance (p = 0.21).

Above 30 ms only the pick and the 6M final model were run, on the same 100
starts:

| Seed 12 model | 40 ms | 50 ms | 60 ms | 80 ms | 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low-noise fine-tune, final (6M) | 38 | 19 | 12 | 9 | 6 |
| **Delay fine-tune, best checkpoint (7.2M)** | 67 | 35 | 19 | 9 | 7 |

At 40 ms the pick succeeded on 34 starts where the 6M model failed, and the
reverse happened 5 times (p < 0.001). At 50 ms it succeeds on 35% of starts,
and from 60 ms on below 20%. With this model on the real car, keep the whole
control loop under about 30 ms (see Limitations).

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

The teacher–student models are taught without a reward. PPO's training reward
is paid per control step. The box is under control while it is less than
25 mm above its resting height and no faster than 0.11 m/s. A push means the
bumper touched the box within the last 0.25 s.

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
stable-baselines3 2.9.0, torch 2.10.0, numpy 2.4.2, tensorboard 2.21.0 and
imageio-ffmpeg 0.8.2 (only for small videos).

```powershell
pip install mujoco gymnasium "stable-baselines3[extra]" tensorboard imageio-ffmpeg
python check_box_push.py   # environment smoke checks
```

## Quick start

Watch seed 14's student on one of the 20 fixed starts (`--start-id` 0–19):

```powershell
python watch_box_push.py --model models\box_push_student_seed_14.zip --hide-time-left --start-id 0
```

Or save the episode as a video instead of opening the viewer: an MP4 at
1280 × 720 and 25 frames per second, played in real time, with the time and
outcome in the corner (`--video-width` and `--video-height` change the size):

```powershell
python watch_box_push.py --model models\box_push_student_seed_14.zip --hide-time-left --start-id 0 --video videos\box_push_student_seed_14_start_0.mp4
```

With imageio-ffmpeg installed, x264 encodes the video at constant quality,
about 0.2 MB for this episode. Without it, OpenCV writes about 2.5 MB per
second of video.

Run it from Python on a random training start:

```python
from stable_baselines3 import PPO
from box_push import BoxPushSettings, make_environment

model = PPO.load("models/box_push_student_seed_14.zip", device="cpu")
env = make_environment(BoxPushSettings(stage="randomized", observe_time_left=False))
obs, info = env.reset(seed=0)
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(info["success"], info["time"])
```

Run both from the repository root: loading a student imports its policy class
from `box_push_policy.py`. The PPO models load and run the same way, for
example `models\box_push_ft26_delay_seed_12_best.zip`.

On the real car, build the same 42 inputs from its sensors and apply the two
actions 100 times a second. Position and heading are in a frame where the
zone's centre is (0.66, 0) and the box is pushed toward +x. The car therefore
needs a localization source, such as an overhead tracking camera.

## How the models were trained

### Teacher–student models

The teacher, `box_push_teacher.py`, is a scripted driver that reads the
simulator's true box pose, so it runs only in simulation. It drives up to the
box and pushes it toward the target. When the bumper meets the box more than
3 cm off centre or more than 0.3 rad askew, it backs off by up to 19 cm, lines
up behind the box again and drives back up to it. It stops once the box fits
the zone with a margin. Its command depends only on the current state, so it
can say what it would do in any state a student reaches.

`teach_box_push.py` copies this driving into a policy that reads only the 42
inputs above, by DAgger (Ross et al., 2011):

1. The teacher drives 400 episodes, and the policy learns its commands.
2. Eight times over, the policy drives 240 episodes, every second one with
   0.05 action noise. The teacher labels every second state with the command
   it would give there, and the policy is retrained on all labels so far.

The policy has two layers of 256 ReLU units, and its inputs are scaled by
fixed means and spreads taken from the teacher's states. Its loss is the
absolute error (L1), with throttle errors weighted 4×. A squared error
(`--loss mse`) learns the mean of the teacher's commands, which near the
teacher's switch between pushing and backing off is a weak push that leaves
the car stuck at the box: in seed 10's pilot it solved 90.7% of the 1,000 new
starts, against 98.5% with L1. Each seed took about 1.4M simulation steps and
8 minutes with 4 worker processes:

```powershell
foreach ($s in 10..14) {
  python teach_box_push.py --seed $s --log-dir runs\box_push_student --output models\box_push_student_seed_$s.zip
}
```

A run keeps a checkpoint per round and `teach_log.json` in
`runs\box_push_student\seed_N`. The model's `_config.json` holds the settings,
each round's history and a check on 300 starts of its own.

The pilot also fine-tuned a student with PPO: `--critic-inputs` here, then
`train_box_push.py --privileged-critic`, whose critic also sees the box. The
car got faster (median 3.8 s against 5.6 s) but not more successful (98.1% of
the 1,000 new starts against 98.5%), so the five students are imitation only.

### PPO models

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

The students take the same flags, with `--tuning-timesteps 1406618`, their mean
number of teaching steps. `evaluate_students.sh` runs every check of the
students in the tables above; from PowerShell, run `bash evaluate_students.sh`
in the repository root. For the 1,000 new starts it calls
`evaluate_student.py`, which runs one student on the 20 fixed, the 100 random
and N new random starts, with no delay, and lists every miss with its start:

```powershell
python evaluate_student.py models\box_push_student_seed_14.zip 14 1000 results\box_push_student_seed_14_new1000.json
```

Each `evaluate_box_push.py` run writes a JSON file (summary, each seed, every
episode), a CSV of the episodes and, for the fixed starts, an SVG heat map.
The five-seed tables come from `results\<run name>_5seeds_<check>.json`, where
the students' run name is `box_push_student`: `nominal`, `latency1`, `latency`
(20 ms), `latency3`, `latency4`, `latency5`, `latency6`, `latency8` and
`latency10` (above 30 ms for the students and the 6M and 8M sets only),
`random100`, `noise` and `mismatch`, and for the students also
`random100_latency5` and `random100_latency10`. The 1,000 new starts are in
`results\box_push_student_seed_N_new1000.json`, and for the first-round
checkpoints in `results\box_push_student_seed_N_round0_new1000.json`.

The seed 12 comparison is in
`results\box_push_seed12_candidates_<condition>.json`; `delay40` to `delay100`
hold only the pick and the 6M final model. It was made with a one-off script,
not in the repository, that calls `evaluate_box_push.evaluate_model` directly,
because the command line needs five models. On the fixed starts that script
reproduces the command line's episodes exactly.

The one-control checks are in `results\<run name>_5seeds_throttle_latency<N>.json`
and `results\<run name>_5seeds_steering_latency<N>.json`, with N = 2 or 3. They
come from another one-off script that runs `evaluate_box_push.py`'s `main()`
with `make_environment` replaced by a wrapper that delays only that command.
Each file names it in `settings.delayed_actions`.

## Repository layout

| Path | Contents |
| --- | --- |
| `box_push.py` | The environment: `BoxPushEnv`, `BoxPushSettings` and the `ActionLatency` and `ActionNoise` wrappers |
| `box_push.xml` | MuJoCo model of the car, box and arena |
| `box_push_teacher.py` | The teacher: a scripted driver that reads the true box pose |
| `teach_box_push.py` | Teacher–student training by DAgger |
| `train_box_push.py` | PPO training: start curriculum, leave cut, validation, noise caps, resuming |
| `box_push_policy.py` | Policy classes: the students' `PrivilegedCriticPolicy` (with `--privileged-critic`, its critic also sees the box) and one for `--hide-time-from-actor`; training and loading a student import it |
| `evaluate_box_push.py` | Five-seed evaluation on fixed or random starts, with delay, noise or physics changes |
| `evaluate_student.py` | One student on the fixed, the 100 random and N new random starts |
| `evaluate_students.sh` | Every check of the five students |
| `watch_box_push.py` | MuJoCo viewer for a trained model, or with `--video` an MP4 of one episode |
| `check_box_push.py` | Smoke checks of the environment, the teacher and the policy classes |
| `BOX_PUSH_SPEC.md` | Full specification and earlier experiments |
| `models\`, `results\`, `runs\`, `videos\` | Trained models and configs, evaluation outputs, training logs, recorded episodes |

## Limitations

- Everything here is in simulation. The students learned from a teacher that
  reads the true box pose, and they read an exact car pose and speeds and a
  lidar with 2 mm of noise. On the car, errors in localization or lidar, and
  anything else the simulator leaves out, can lead them into states they never
  saw.
- The students were taught without a delay, and why they hold up to 100 ms
  here is not established. These policies have no memory, so a late sensor
  reading hurts like a late command: camera, lidar, radio and motor-controller
  delays all add up. The simulated steering already lags like a servo,
  reaching 63% of a step command in 30–70 ms.
- The PPO cars never back off to re-centre the box; the scripted teacher, which
  does, solves 994 of the 1,000 new starts. Their success without a delay
  levelled off at about 73% across seeds and depends on the seed: seed 11
  scores 25–35% without a delay and 0% with a 10 or 20 ms delay. The 6M models
  were replayed on all 120 test starts per seed. 166 of their 177 misses leave
  the box short of the zone or beside it. In 119 of those the car is still
  pressing on the box at about 11–14% throttle, just under the roughly 15%
  needed to slide it. They tolerate little delay, mostly because of the
  throttle: the Dec 14 pick keeps about 80% up to 30 ms but 35% at 50 ms.
- The motors, steering servo, wheelbase and wheel spacing in the model are
  estimates for a hobby car of this size. Measure the real car's top speed,
  turning radius and control delay before relying on the simulator. Time the
  delay end to end, from a change in the world to the wheels responding, above
  all on the throttle.
