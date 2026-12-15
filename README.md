# Learning to Push a Box with a Mecanum Robot

**Imitation learning from a privileged scripted teacher (DAgger) in MuJoCo,
for a real SNC380 mecanum-wheel robot.**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![MuJoCo 3.16](https://img.shields.io/badge/MuJoCo-3.16-0F62FE)
![Gymnasium 1.4](https://img.shields.io/badge/Gymnasium-1.4-2E7D32)
![Stable-Baselines3 2.9](https://img.shields.io/badge/Stable--Baselines3-2.9-7B1FA2)
![Status: simulation](https://img.shields.io/badge/status-simulation%20only-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

<p align="center">
  <img src="docs/media/mecanum_encoder_student_seed_11_start_0.gif" width="720"
       alt="Simulated mecanum robot pushing a blue carton into the green target zone">
  <br>
  <em>Seed 11's encoder-motor policy on fixed test start 0: the carton rests in
  the zone after 3.4 s (MuJoCo, real time).</em>
</p>

A small robot learns, in simulation, to push a 15 cm carton into a 30 cm
square zone and leave it at rest there, using only its own sensors: its pose,
its speeds and a 32-ray lidar. The policies imitate a scripted driver that
knows the box's true position (teacher–student with DAgger). They are trained
on robots whose motors and sensors change from episode to episode, so that
they can carry over to the real robot: an SNC380 mecanum-wheel kit with four
TT gear motors. An earlier steered-car version of the task, trained with PPO
on a shaped reward, serves as the baseline.

## Highlights

- **99.96% success** on 5,600 test starts per model set (five seeds), in a
  median 2.8 s, for the mecanum robot with encoder motors.
- **Robust beyond training:** 99.95–100% with up to 100 ms of control delay,
  doubled motor friction, a battery at 80–140% of 6 V, tripled sensor noise or
  encoders as coarse as 20 counts per wheel turn.
- **Cheap to train:** about 6 minutes and under 1M simulation steps per robot
  policy on an 8-core laptop, with no reward function.
- **Far ahead of the RL baseline:** on the steered car, PPO with a shaped
  reward levelled off at about 73% of the fixed test starts. The imitation
  policies solve all of them, also with up to 100 ms of delay.
- **Status:** simulation only. The robot model uses estimated dimensions, so
  the robot must be measured and the policies re-taught before the first
  hardware test.

## Contents

- [Results](#results)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Deploying on the real robot](#deploying-on-the-real-robot)
- [Training](#training)
- [Evaluation](#evaluation)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [Project history](#project-history)
- [References](#references)
- [License](#license)

## Results

Each figure covers five independently trained policies (seeds 10–14), run
with deterministic actions. A start succeeds when the whole box ends inside
the zone and stays there, nearly still, for 0.5 s, within 15 s. Success is
the mean over the seeds; times are the median of the seeds' median times to
success on the 100 standard random starts. The full tables, per-seed results
and failure analyses are in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

### Mecanum robot (target hardware)

Two model sets: one for the kit's plain TT motors, whose commands set the
motor voltages, and one for TT motors with encoders, whose commands are wheel
speeds held by a controller on the robot. Unless a row says otherwise, the
test robot varies as in training: motor gains within ±15%, motor friction
within ±30%, a 10 Hz spinning lidar and noisy pose and speed readings.

| Condition | Starts per seed | Plain motors: success (%) | Time (s) | Encoder motors: success (%) | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| As trained: 1,000 new starts plus 120 test starts | 1,120 | 99.96 | 3.6 | 99.96 | 2.8 |
| 100 ms control delay | 420 | 99.95 | 3.5 | 99.95 | 2.9 |
| Ideal sensors and motors | 120 | 100 | 3.2 | 100 | 2.6 |
| Sensor noise ×3 (lidar ×2) | 120 | 99.5 | 6.4 | 100 | 4.4 |
| Motor friction ×2 | 120 | 98.7 | 7.1 | 100 | 3.0 |
| Battery at 80% of 6 V | 120 | 100 | 5.1 | 100 | 2.8 |
| Heavier box, slipperier floor | 120 | 100 | 3.8 | 100 | 2.8 |
| Action noise 0.05 | 120 | 100 | 3.7 | 100 | 3.8 |
| Encoders with 20 counts per wheel turn | 120 | — | — | 100 | 2.9 |

Encoder motors make the robot about a quarter faster and insensitive to
friction and battery voltage. The trade-off: without the plain motors' dead
zone, small wrong commands move the wheels, which is why action noise slows
the encoder policies.

### Steered car: imitation against PPO

| Check (mean of five seeds, %) | Teacher–student | PPO, best set (6M steps) |
| --- | ---: | ---: |
| 20 fixed starts | 100 | 73 |
| 20 fixed starts, worst seed | 100 | 35 |
| 20 fixed starts, 20 / 50 / 100 ms delay | 100 / 100 / 100 | 53 / 5 / 2 |
| 20 fixed starts, action noise 0.05 | 100 | 72 |
| 20 fixed starts, heavier box, slipperier floor | 100 | 71 |
| 100 random starts | 99.2 | 70 |

PPO levelled off because its cars never learned to back off and re-centre on
the box. The scripted teacher does, and imitation passes that on in minutes.
On 1,000 new random starts, the car's policies solve 98.7–99.5% per seed.

### Recommended models

| Use | Model | Test record |
| --- | --- | --- |
| Real robot, encoder motors | `models/box_push_mecanum_encoder_student_seed_11.zip` | No misses in 4,300 starts |
| Real robot, plain motors | `models/box_push_mecanum_student_seed_11.zip` | 1 miss in 3,940 starts |
| Steered car | `models/box_push_student_seed_14.zip` | 99.4% of 1,000 new starts |

Both robot picks are provisional and were chosen after the results were in
(seeds 10 and 14 also had no misses with encoder motors). Re-teach and pick
again once the robot has been measured.

## Quick start

### Installation

Requires Python 3.11 (tested with 3.11.9 on Windows 11).
[`requirements.txt`](requirements.txt) pins the package versions that every
result was produced with. Run every command from the repository root.

```bash
pip install -r requirements.txt   # preferably in a virtual environment
python check_box_push.py          # smoke checks of the environment, vehicles, teachers and policies
```

No GPU is needed. On Linux, PyPI's PyTorch wheel also installs large CUDA
libraries. To skip them, install the CPU build first:
`pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`.

### Watch a trained robot

```bash
python watch_box_push.py --model models/box_push_mecanum_encoder_student_seed_11.zip --as-taught --start-id 0
```

- `--as-taught` loads the settings the policy was trained with: encoder
  motors, randomized motors, a 10 Hz lidar capped at 0.6 m and sensor noise.
  Without it the motors would take the policy's commands as voltages and the
  lidar would read to 1 m, neither of which it ever saw.
- `--start-id` picks one of the 20 fixed test starts (0–19).
  `--latency-steps N` adds N × 10 ms of control delay, and `--set FIELD=VALUE`
  changes any `BoxPushSettings` field, for example
  `--set motor_friction_scale=2`.
- The viewer plays the episode once in real time and keeps the final scene
  until the window is closed. Tab and Shift+Tab hide its side panels.

The plain-motor policies (`models/box_push_mecanum_student_seed_N.zip`) run
the same way. The car's run with `--hide-time-left` instead:

```bash
python watch_box_push.py --model models/box_push_student_seed_14.zip --hide-time-left --start-id 0
```

### Record a video

```bash
python watch_box_push.py --model models/box_push_mecanum_encoder_student_seed_11.zip --as-taught --start-id 0 --video videos/box_push_mecanum_encoder_student_seed_11_start_0.mp4
```

The MP4 is 1280 × 720 at 25 frames per second, in real time, with the time
and outcome in the corner (`--video-width` and `--video-height` change the
size). With imageio-ffmpeg, x264 encodes an episode in about 0.2 MB; without
it, OpenCV writes about 2.5 MB per second of video.

### Run a policy from Python

```python
from stable_baselines3 import PPO
from box_push import make_environment
from evaluate_box_push import taught_settings

path = "models/box_push_mecanum_encoder_student_seed_11.zip"
model = PPO.load(path, device="cpu")
env = make_environment(taught_settings(path))
obs, info = env.reset(seed=0)
done = False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(info["success"], info["time"])
```

Loading a policy imports its class from `box_push_policy.py`. The PPO models
have no taught settings to load: give them
`BoxPushSettings(stage="randomized", observe_time_left=False)`.

## How it works

### The task

| | |
| --- | --- |
| Robot (real test) | SNC380 mecanum-wheel kit with four TT gear motors: 0.70 kg with battery, controller and lidar, 203 × 155 mm plate, 60 mm wheels (estimates until measured). It drives forward, sideways and turns on the spot (`box_push_mecanum.xml`) |
| Car (baseline) | 500 g, 180 × 140 × 89 mm, 66 mm wheels; four driven wheels and steering up to ±0.55 rad (`box_push.xml`) |
| Box | 15 × 15 × 10 cm carton, 0.3 kg, sliding friction 0.35 on the floor; it starts to slide at about 15% of the car's throttle, or a forward command of 0.3 on the robot's plain motors (any forward speed with encoder motors) |
| Zone | 0.30 m square centred at x = 0.66 m, y = 0 |
| Success | The whole box footprint in the zone, the box under control and moving at most 0.011 m/s, for 50 control steps (0.5 s) |
| Timing | 100 control steps per second (2 ms physics step); an episode ends after 1,500 steps (15 s) |
| Training starts | Box 0.09–0.50 m before the target and up to 0.10 m to the side; vehicle touching it from behind, up to 55 mm off-centre |
| Actions | Car: throttle and steering. Robot: forward, sideways (positive = left) and turn (positive = anticlockwise), mixed into four wheel commands: voltages with plain motors, speeds with encoder motors. Each in [−1, 1] |

The policy sees 42 numbers:

| Index | Input |
| --- | --- |
| 0–1 | Vehicle position x, y (m), arena frame |
| 2–3 | Sine and cosine of the vehicle's heading |
| 4–6 | Forward and sideways speed (m/s) and yaw rate (rad/s), vehicle frame |
| 7–38 | Lidar: 32 ranges (m), one every 11.25°, starting straight behind the vehicle and turning anticlockwise, scanning 84.5 mm above the ground; capped at 1 m (0.6 m for the robot, whose lidar spins at 10 Hz) |
| 39–40 | Target x, y (m): 0.66, 0 |
| 41 | Fraction of the episode left; 0 for every model here (`--hide-time-left`) |

### Teacher–student training

Each vehicle has a scripted teacher that reads the simulator's true box pose,
which the real robot will not have. It approaches, pushes while the box is
centred and square on the bumper, and otherwise backs off or slides sideways
to line up again. It stops once the box fits the zone with a margin. Its
command depends only on the current state, so it can label any state a
student reaches.

`teach_box_push.py` distils it into a policy that sees only the 42 inputs,
with DAgger [[1]](#references):

1. The teacher drives 400 episodes, and the policy learns its commands.
2. Eight times over, the policy drives 240 episodes (every second one with
   0.05 action noise). The teacher labels every second state with the command
   it would give there, and the policy is retrained on all labels so far.

The policy is an MLP with two layers of 256 ReLU units and inputs scaled by
fixed statistics of the teacher's states. It is trained with an L1 loss, with
forward errors weighted 4×. A squared error averages the teacher's push and
back-off commands into a weak push that stalls at the box: 90.7% against
98.5% of 1,000 new starts in the car's pilot.

For the robot, every episode runs on a different robot: each motor's gain
within ±15% and its friction within ±30% of nominal, a lidar spinning at
10 Hz with 1 cm noise and capped at 0.6 m, and noise on position (3 mm),
heading (0.02 rad), speeds (0.03 m/s) and turn rate (0.05 rad/s). The teacher
always labels from the true state.

### Wheel speed control (encoder motors)

With `BoxPushSettings(wheel_control="speed")`, the actions are speed set
points: 1 means 0.4 m/s forward or sideways, or 3.1 rad/s of turn. They are
mixed into four wheel speeds. Every 2 ms, each wheel's controller (the loop
the robot's microcontroller must run):

1. ramps its set point at up to 2 m/s² at the rim;
2. estimates the wheel's speed from its encoder counts (576 per wheel turn)
   over the last 20 ms;
3. drives the motor by feedforward plus PI, with anti-windup.

A step reaches 90% of the set speed in 0.04–0.07 s, with at most 1.4%
overshoot driving straight. [`BOX_PUSH_SPEC.md`](BOX_PUSH_SPEC.md) gives the
equations and constants.

## Deploying on the real robot

Build the same 42 inputs from the robot's sensors 100 times a second, run the
policy, and send its three commands through the same mixer
(`mecanum_wheel_commands` in `box_push.py`).

- **Commands.** For the encoder policies, the mixer's four outputs times 13.3
  (0.4 m/s over the 3 cm wheel radius) are the wheels' speed set points in
  rad/s. For the plain-motor policies, 1 means full motor voltage.
- **Speed loop.** Run the loop above every 2 ms with the same numbers (the
  `MECANUM_SPEED_*` constants in `box_push.py`). Before trying a policy,
  compare a step response on the floor with the simulator's.
- **Encoders.** Two-channel hall encoders on the motor shaft fit the model: a
  1:48 TT motor with 3 pulses per motor turn gives 576 counts per wheel turn
  when every edge of both channels is counted. Slotted 20-slot discs also
  passed in simulation, but they make the wheel speed rough, and a single
  slot sensor cannot tell the direction.
- **Pose.** Position and heading are in a frame where the zone's centre is
  (0.66, 0) and the box is pushed toward +x, so the robot needs a
  localization source such as an overhead tracking camera.
- **Speeds.** The forward and sideways speeds and the yaw rate are in the
  robot's frame and must be measured, not taken from the commands. Encoders
  give them through the inverse of the mixer: the forward speed is the mean
  of the four rim speeds, the sideways speed their mean with the signs of
  `MECANUM_SIDE`, and the yaw rate their mean with the signs of
  `MECANUM_TURN`, divided by 0.1275 m. Rollers slip, though, so check these
  against the camera first. Without encoders, use the camera or an IMU.
- **Lidar.** For each of the 32 directions, use the reading nearest it from
  the latest pass, capped at 0.6 m, with no return read as 0.6. The box sits
  0.109 m from the lidar while pushing, so its minimum range must be below
  that: an LD06 or LD19 (0.02 m, 10 Hz) fits, an RPLIDAR A1 (0.15 m) does
  not. Keep the floor within 0.6 m of the robot's path clear of everything
  but the box.
- **Wheel pattern.** A pure sideways command must move the robot left
  without turning. If it does not, the wheels are in the other mecanum
  pattern: swap them diagonally.
- **Measure first.** Measure the wheel diameter and spacing, the total mass,
  the bumper and lidar positions, the top speed at a few PWM levels in each
  direction, the smallest PWM that moves the robot, its drift on a straight
  command, the delay from a command to the wheels moving, and the encoder
  counts per wheel turn. Put them into `box_push_mecanum.xml` and the
  `MECANUM_*` constants in `box_push.py`, then re-teach (about 6 minutes a
  seed).

## Training

Robot policies, plain motors (PowerShell; each seed takes about 6 minutes):

```powershell
foreach ($s in 10..14) {
  python teach_box_push.py --seed $s --vehicle mecanum `
    --motor-spread 0.15 --motor-friction-spread 0.3 `
    --lidar-scan-rate 10 --lidar-max-range 0.6 --lidar-noise 0.01 `
    --pose-noise 0.003 --heading-noise 0.02 --speed-noise 0.03 --turn-rate-noise 0.05 `
    --log-dir runs/box_push_mecanum_student --output models/box_push_mecanum_student_seed_$s.zip
}
```

For encoder motors, add `--wheel-control speed` and name the outputs
`box_push_mecanum_encoder_student`. The car's policies use the defaults:

```powershell
foreach ($s in 10..14) {
  python teach_box_push.py --seed $s --log-dir runs/box_push_student --output models/box_push_student_seed_$s.zip
}
```

Each run keeps a checkpoint per round and `teach_log.json` in its log folder.
The model's `_config.json` records the settings, the teacher's constants, each
round's history and a final check on 300 starts. The PPO baseline is trained
with `train_box_push.py`; its recipe, reward and results are in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md#ppo-baseline).

## Evaluation

| Script | Purpose |
| --- | --- |
| `evaluate_mecanum_students.sh [PREFIX]` | Every check of five robot policies; `PREFIX` is `box_push_mecanum_student` (default) or `box_push_mecanum_encoder_student` |
| `evaluate_students.sh` | Every check of the five car policies |
| `evaluate_student.py` | One policy on the 20 fixed, the 100 standard random and N new random starts, with an optional delay, its taught settings (`--as-taught`), other settings (`--set`) or action noise (`--action-noise`) |
| `evaluate_box_push.py` | Five-seed evaluation on fixed or random starts, with delay, noise or physics changes |

From PowerShell, run the shell scripts with `bash`. For example:

```bash
bash evaluate_mecanum_students.sh box_push_mecanum_encoder_student
python evaluate_student.py models/box_push_mecanum_encoder_student_seed_11.zip 11 1000 results/box_push_mecanum_encoder_student_seed_11_new1000.json 4 --as-taught
python evaluate_student.py models/box_push_mecanum_encoder_student_seed_11.zip 11 0 results/box_push_mecanum_encoder_student_seed_11_friction2.json 4 --as-taught --set motor_friction_scale=2
```

`evaluate_student.py` writes a JSON report that lists each miss with its
start; `evaluate_box_push.py` writes a JSON report of every episode, a CSV and,
for the fixed starts, an SVG heat map. The naming of all result files is
described in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md#evaluation-and-result-files).

## Repository structure

| Path | Contents |
| --- | --- |
| `box_push.py` | The environment: `BoxPushEnv`, `BoxPushSettings` (including the robot's wheel speed loop) and the `ActionLatency` and `ActionNoise` wrappers |
| `box_push.xml`, `box_push_mecanum.xml` | MuJoCo models of the car and of the mecanum robot (`vehicle="mecanum"`); the robot file's header lists every estimated dimension |
| `box_push_teacher.py`, `box_push_mecanum_teacher.py` | Scripted teachers for the car and the robot |
| `teach_box_push.py` | Teacher–student training by DAgger |
| `train_box_push.py` | PPO training for the baseline: start curriculum, leave cut, validation, noise caps, resuming |
| `box_push_policy.py` | Policy classes, such as the students' `PrivilegedCriticPolicy`; training and loading a policy import it |
| `evaluate_*.py`, `evaluate_*.sh` | Evaluation (see [Evaluation](#evaluation)) |
| `watch_box_push.py` | MuJoCo viewer for a trained model, or an MP4 of one episode with `--video` |
| `check_box_push.py` | Smoke checks of the environment, both vehicles, the teachers and the policy classes |
| `BOX_PUSH_SPEC.md` | Full specification of the environment and the earliest experiments |
| `docs/EXPERIMENTS.md` | All results, failure analyses, model picks, the PPO baseline and result-file naming |
| `requirements.txt` | The package versions used for every result |
| `models/`, `results/`, `runs/`, `videos/` | Trained models with their configs, evaluation reports, training logs and recorded episodes |

## Limitations

- **Simulation only.** No policy has run on hardware yet. The teacher reads
  the true box pose. The car's policies read an exact pose and speeds and a
  lidar with 2 mm of noise; the robot's read noisy ones. Anything the
  simulator leaves out can still lead the policies into states they never
  saw.
- **Estimated robot.** The robot model is built from the kit's listing and
  typical parts: wheel size and spacing, mass, bumper and lidar positions,
  motor speed and torque, gearbox friction, roller grip and bumper friction
  are estimates (see [Measure first](#deploying-on-the-real-robot)).
- **Ideal encoders.** The simulated encoders sit on wheels that do not slip
  and always know the direction. The speed loop's gains were tuned in
  simulation only: if the real step response differs, update the
  `MECANUM_SPEED_*` constants or the motor model and re-teach.
- **Plain motors.** Without encoders, a command sets the voltage, not the
  speed, so the speed changes with the battery and from motor to motor. The
  plain-motor policies correct for this from the measured speeds, so those
  inputs must be real measurements.
- **Simple rollers.** Mecanum rollers are modelled only as a grip limit along
  each roller's axis on a flat, rigid floor. Roller play, rolling resistance
  that changes with direction, and bumps are left out.
- **Delay.** The policies were trained without a delay, and why they hold up
  to 100 ms is not established. They have no memory, so a late sensor reading
  hurts like a late command: camera, lidar, radio and motor-controller delays
  all add up. The simulated car steering already lags like a servo, reaching
  63% of a step command in 30–70 ms.
- **PPO baseline.** Its success depends on the seed, and it tolerates little
  delay, mostly because of the throttle (see
  [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md#limitations-of-the-baseline)).

## Project history

| Date | Milestone |
| --- | --- |
| 2026-11-26 | Box-pushing task in MuJoCo with the steered car; the first PPO policies solve 13% of the fixed starts |
| 2026-11-27 | Lidar observations, carton friction and a revised reward |
| 2026-12-06 | Real-size car; a start curriculum and an early cut when the car leaves the box make every PPO seed learn |
| 2026-12-14 | An alignment reward and low-noise fine-tuning bring PPO to 73% of the fixed starts (worst seed 35%) |
| 2026-12-15 | Teacher–student with DAgger on the car: 98.7–99.5% of 1,000 new starts per seed |
| 2026-12-15 | The real robot is an SNC380 mecanum kit; simulator, teacher and policies rebuilt: 99.96% of test starts |
| 2026-12-15 | Encoder motors with a wheel speed loop: 99.96% in 2.8 s, unaffected by doubled friction or a weak battery |

## References

1. S. Ross, G. Gordon and D. Bagnell. *A Reduction of Imitation Learning and
   Structured Prediction to No-Regret Online Learning.* AISTATS 2011.
   [PMLR 15:627–635](https://proceedings.mlr.press/v15/ross11a.html).
2. [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org)
   and [Stable-Baselines3](https://stable-baselines3.readthedocs.io).

## License

Released under the [MIT License](LICENSE).
