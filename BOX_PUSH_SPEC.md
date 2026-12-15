# Configurable MuJoCo Box-Pushing Environment

The box-pushing task is the single task definition. Curriculum, action latency,
action noise, and physics mismatch change settings or wrap this same environment;
they do not define separate tasks.

## Task

A four-wheel car must push a free box into a fixed target zone and keep it there
for consecutive control steps. The simulator uses `box_push.xml` and a 0.002 s
physics timestep. Episodes end on success or truncate at the configurable
horizon.

### Real-size car (2026-12-06)

The model matches the real car: 500 g, 180 mm long, 140 mm wide, 89 mm tall,
with 66 mm wheels. Wheel width (25 mm, so wheel centres are 115 mm apart) and
wheelbase (105 mm) were not measured and are assumed. A full-width bumper sits
in front of the front tyres. The box is a 15 x 15 x 10 cm, 0.3 kg carton, and
all task distances are the earlier 0.82 m car's values times about 0.22
(`SCALE` in `box_push.py`): target at 0.66 m, square zone half-width 0.15 m.
Speeds scale the same way, so the task takes about as many seconds as before:
top speed is 0.86 m/s (3.96 m/s before) and the 0.17 s acceleration time is
short, as for a small electric car. The 4 drive motors give 7 N of stall force
together, just below the 7.4 N the tyres can grip. The box needs 1.03 N to
slide, so pushing starts at about 15% throttle and the box exceeds its speed
limit above about 30%. At full steering lock and 20% throttle the car turns on
a 0.22 m radius (1.2 car lengths; 1.4 before). The car's mass, motor forces
and steering servo are estimates for a hobby car of this size; measure the
real car's top speed and turning radius to calibrate them.

Before this change the reported car and box speeds were wrong. The velocity
was read in the car's inertial frame. Once the bumper was added, that frame's
axes were rotated about 90 degrees from the car's, so the forward speed came
out about 13 times too low. The speed penalty, the box speed limit, the
success speed check and the policy's velocity inputs were all affected. They
now use the car's body frame, or world axes for the box.

The observation contains car planar position and heading, car-frame
forward/lateral/yaw velocity, a 360-degree range-only LiDAR scan, and target
planar position, then the fraction of the episode remaining (1 at reset, 0
at the time limit). PPO uses `gamma = 0.999`, so a state's value depends on how
much step cost remains, and the policy cannot infer that from the other
observations. The default LiDAR is on the roof, scanning 84.5 mm above the
ground (below the box's 100 mm top), with 32 rays, a 1 m maximum range, and
2 mm Gaussian range noise; no return is reported as maximum range. The car's own
geometry is excluded from the scan. The box pose is not exposed directly to the
policy. Actions are two finite values in `[-1, 1]`: throttle, applied equally
to all four drive motors, and steering, scaled so that `±1` reaches the
`±0.55 rad` steering-joint limit. With independent wheel torques a random
policy turns the car like a tank whenever the left and right torques differ.
`throttle_limit` (default `1.0`, no cap; `--throttle-limit` in the training,
evaluation and viewer scripts) clips the throttle command to
`±throttle_limit`. At `0.25` a steady push keeps the box under its speed limit
and the car under its own. The action space stays `[-1, 1]`, so a model
trained without the cap can continue training under it.

An optional forward camera (`front_cam`, at the front edge of the roof, 87 mm
above the ground, 15 degrees down, 90-degree vertical field of view) can be added
with `BoxPushSettings(camera=True)` or `--camera` in the training, evaluation
and viewer scripts. The observation then becomes a dict: `state` is the vector
above and `image` is a `48x48x3` uint8 RGB frame (`--camera-width` and
`--camera-height`, at least 36 pixels each). Training uses SB3's
`MultiInputPolicy`, which adds a CNN encoder for the image. The policy camera
renders without shadows, which made each frame about 4x cheaper on the
integrated GPU used here. Its mount has no mass or contacts and is invisible to
the LiDAR, so camera-off runs are unchanged. Camera and LiDAR-only models need
matching `--camera` flags at evaluation, because their observation spaces
differ.

The shaped reward uses box progress toward the target, plus a small
`-0.01` step cost and a `+10` success reward. Box-to-target progress is scaled by `box_progress_reward_scale` (default `22.7`
per metre, which is 5 per metre divided by the 0.22 scale). Positive progress
is credited only while the front bumper is in recent contact with the box: it
touched the box within the contact grace time (default `0.25 s`). Pushing makes
the bumper bounce on and off the box for a few control steps at a time, and the
box keeps sliding during those gaps, so they count as pushing. Moving the box
toward the target after a kick, once contact has lapsed, does not earn that
reward. Success requires the
box's full yaw-adjusted footprint to fit inside the square target zone while the
box is nearly at rest (`success_max_box_speed`, default `0.011 m/s`) for 50
consecutive control steps (0.5 s) by default, so a box sliding through the zone
does not count. Reward shaping and success also require the box
to remain near the ground and below the configurable speed limit, which
defaults to `0.11 m/s`. Additional penalties discourage car speeds above
`0.22 m/s` and pushing the box through or out of the target zone. Defaults are a
speed-penalty weight of `22.7` per m/s and a `2.0` target-overshoot penalty. Overshoot means the box centre's path
during a step touched the square zone and ended outside it. The speed penalty scales with excess
speed and elapsed control time; the target-overshoot penalty is applied once
per event. There is no contact-loss penalty: the push reward already stops once
contact lapses, and stopping to let the box settle in the zone, the correct
ending, always loses contact. Contact counts as lost (reported as
`lost_bumper_contact` in the step info) only after the bumper has been off the
box for the full grace time. There is no separate box-lift penalty: the policy cannot observe box
height, and a box centre more than 25 mm above its resting height already counts as not physically
controlled, which costs `uncontrolled_box_penalty` (default `0.05`, five times
the step cost) per step and switches off shaping and success. There is no
car-to-box approach term: episodes start with the car touching the box, and
closing the distance between centres does not mean being behind the box.
Episodes start with the car's front, including the front wheels, 1 mm into the
box's rear face, allowing for both yaws, so the car can push from rest without
a launch impulse at reset.

### Real robot: mecanum kit (2026-12-15)

The robot for the real test is not the steered car above but an SNC380
mecanum chassis kit (single layer): an aluminium plate with four TT gear
motors (1:48) and four mecanum wheels. The listing gives 430 g, about
203 x 155 x 63 mm and 3-9 V; it includes no controller, motor driver, battery
or sensors. `BoxPushSettings(vehicle="mecanum")` (`--vehicle mecanum` in
`teach_box_push.py` and `evaluate_box_push.py`) switches to it. The model is
`box_push_mecanum.xml`, and every task setting, the 42 inputs and the success
rule stay as they are. The car remains the default, and its results replay
bit for bit.

The dimensions are estimates until the assembled robot is measured: 60 mm
wheels; wheel centres 63 mm ahead of and behind the centre and 64.5 mm to
each side; 0.70 kg in all (the kit plus about 270 g of battery, driver,
controller and lidar). A flat 150 mm bumper on brackets has its face 110 mm
ahead of the centre, 12-55 mm above the floor. The lidar scans 84.5 mm above
the floor, as on the car, and reads the box 0.109 m ahead while pushing. The
constants sit at the top of `box_push.py` (`MECANUM_GEOMETRY` and the
`MECANUM_*` values) and in the XML, whose header lists them.

The chassis slides on the floor on three joints (x, y and heading), and the
wheels are not simulated as bodies. Every 2 ms physics step, each wheel's
motor gives `torque = stall * (gain * command - speed / no_load_speed) -
friction`. A full command is taken as 6 V: 200 RPM with no load and
0.8 kg cm at stall (Adafruit's data for the TT motor). Gearbox and roller
friction is an estimated 15% of stall, so a wheel hardly turns below a 0.15
command. The force on the floor is the torque over the wheel radius, capped
by the roller's grip: 0.6 times the wheel's share of the weight, divided by
sqrt(2), because a mecanum wheel pushes only along its floor roller's 45 degree
axis. The joints' armature stands in for the motors' reflected rotor inertia.
With no load the robot reaches 0.53 m/s at a full forward command, 63% of
it within 0.14 s, and 0.22 m/s at 0.5. Sideways moves are as fast as forward ones, and it
turns on the spot at up to 4.9 rad/s. The box starts to slide at a forward
command of about 0.3. The bumper-box friction is 0.5 (`bumper_friction`),
where the car's is MuJoCo's default of 1.5: a smooth bumper lets the robot
slide along the box face. The robot's other parts never touch the floor.

The actions are three values in `[-1, 1]`: forward, sideways (positive =
left) and turn (positive = anticlockwise). `mecanum_wheel_commands` mixes
them into the four wheel commands (front left, front right, rear left, rear
right): `forward + side * sideways + turn_sign * turn`, with `side = (-1, 1,
1, -1)` and `turn_sign = (-1, 1, -1, 1)`. When any wheel would exceed 1, all
four are scaled down together, so the robot keeps its direction at a lower
speed. The real controller must use the same mixer, with command 1 = full
motor voltage. Its wheels must be mounted in the standard pattern: a pure
sideways command moves the robot left without turning; otherwise swap the
wheels diagonally.

Settings for what the real robot may differ in, all off by default:

- `motor_voltage_scale` multiplies every motor's gain (battery voltage over
  6 V). `motor_spread` draws each motor's gain within that fraction of it,
  and `motor_friction_spread` its friction within that fraction of
  `MECANUM_FRICTION_TORQUE * motor_friction_scale`, once per episode from
  their own random stream: the starts and the lidar noise do not change.
- `lidar_scan_rate_hz` makes the lidar spin (a 10 Hz LD06 or LD19 is the
  intended sensor). Each ray then keeps its last reading until the head
  passes it, from a random phase each episode; `lidar_clockwise` reverses
  the spin.
- `pose_noise_std` (x and y, m), `heading_noise_std` (rad), `speed_noise_std`
  (forward and sideways, m/s) and `turn_rate_noise_std` (rad/s) add Gaussian
  noise to the robot's own inputs at every step, from another stream. On the
  robot they come from a tracking camera and a gyro, not from the wheels.

With encoder motors (`wheel_control="speed"`, `--wheel-control speed`) the
actions are speeds instead of voltages: a full command asks for 0.4 m/s
forward or sideways, or 3.1 rad/s of turn (`MECANUM_SPEED_COMMAND_MAX`),
mixed into four wheel set points as above. The robot's controller then holds
each wheel at its set point, and the simulator runs the same loop every 2 ms
physics step:

1. Move the wheel's set point toward the one asked for, by at most 2 m/s^2
   at the rim (`MECANUM_SPEED_RAMP`), which keeps the wheel within its grip.
2. Read the encoder: 576 counts per wheel revolution
   (`encoder_counts_per_rev`), as a 1:48 TT motor's hall encoder gives
   counting every edge of both channels. Estimate the wheel's speed from the
   counts over the last 20 ms.
3. Set the motor command to `set / no_load_speed + 0.1 * sign(set) +
   0.0025 * change of set per second + 0.05 * error + 0.7 * integral of
   error`, speeds in rad/s at the wheel, clipped to [-1, 1]. The integral
   stops growing while the command is clipped.

A step reaches 90% in 0.04-0.07 s, with at most 1.4% overshoot driving
straight, 11% turning and 6% pushing the box. The robot holds the set speed
exactly with the motors' friction doubled, the battery at 80% or the motors
30% apart, and creeps at 0.02 m/s where the plain motors stand still. The
real controller must run the same loop with the same numbers (the
`MECANUM_SPEED_*` constants in `box_push.py`). The wheels are taken not to
slip, so the encoders read the speed the chassis motion implies.

`box_push_mecanum_teacher.py` is the scripted teacher for this robot. Like
the car's teacher it reads the true state and has no memory. It pushes while
the bumper touches the box squarely and near its centre: forward, turning
toward the target and sliding sideways toward the box's centre. Otherwise it
lines up on the push line through the box centre, square to the face nearest
the aim direction. While more than 1.5 cm off that line or 0.125 rad askew it
holds back from the box (up to 3 cm), backing off first if it was touching.
It plans speeds in the robot's frame. For encoder motors those speeds are
its actions; for plain motors it adds feedback on the measured speeds. It
stops once the box fits the zone with a margin. It solves 1,000 of
1,000 new random starts (median 3.3 s) and all 20 fixed starts (median
3.6 s), and 999-1,000 of 1,000 with motor spread, doubled motor friction, a weak battery, bumper
friction from 0.35 to 1.0, or a heavier box on a slipperier floor. With encoder
motors it solves 1,000 of 1,000 in a median 2.6 s, and 999-1,000 with
doubled motor friction, a weak battery or motors 30% apart.

Evaluating a mecanum model uses the fixed starts placed for its bumper
(`fixed_evaluation_starts(..., GEOMETRIES["mecanum"])`); `evaluate_student.py`
and `watch_box_push.py` detect the robot from the model's three actions, and
their `--as-taught` option runs a student in the settings it was taught with.
Five students taught with the motor and sensor variation above
(`docs/EXPERIMENTS.md`, "Mecanum robot students") solve 5,598 of 5,600 test starts in those settings.
They keep 100% up to 50 ms of control delay and 98.7-100% under the other
changes tested. Five more, taught for encoder motors (`--wheel-control speed`,
`models/box_push_mecanum_encoder_student_seed_N.zip`), also solve 5,598 of
5,600, in a median 2.8 s against 3.6 s, and 99.95-100% under every change
tested, including up to 100 ms of delay, doubled motor friction, a battery at
80-140% of 6 V and encoders with 20-144 counts per wheel turn. Their misses
are an early stop with a box corner 2-3 mm out of the zone (seed 13) and, with
a 100 ms delay, small forward commands that the encoder motors follow and the
plain motors' dead zone would ignore (seed 12). `evaluate_mecanum_students.sh
box_push_mecanum_encoder_student` reruns their checks.

## Curriculum and settings

`BoxPushSettings` centralizes target location and square-zone half-width,
success hold time, horizon, frame skip, box speed limit, speed and event
penalty weights, physics mismatch scales, and curriculum stage. The easy stage
starts aligned, with the box `easy_box_distance` (default `0.09 m`) before the
target, so about 15 mm of pushing fits it in the zone and an untrained policy
can discover the success reward. The task is pushing from behind: the randomized stage offsets the car
sideways from the box by at most `car_lateral_offset_max` (default `0.055 m`),
where the bumper still overlaps the box, and the fixed evaluation starts put
the box 0.35 m before the target with car offsets of `-44` to `44 mm`. Results
from before 2026-12-06 are not comparable: the car, box, arena and grid all
changed. The randomized stage also
varies the box's lateral position, headings, and box distance: by default the box starts 0.09 to 0.50 m
before the target (`randomized_box_distance_min` and `_max`) and up to
0.10 m to either side (`randomized_box_lateral_max`), so some starts
stay as winnable as the easy stage while others are far. Episodes last up to
1,500 control steps (15 s). In a scripted check, pushing at 25% throttle
and then stopping brings the box from the 0.35 m evaluation start into the
zone in 4.8 s, including the 0.5 s hold.
`reset(options={"start_pose": ...})` supports exact reproducible starts.

`ActionLatency` delays actions by a configurable number of control steps.
`ActionNoise` adds seeded Gaussian action noise and clips to the action bounds.
Both are Gymnasium wrappers around `BoxPushEnv`; they can be independently
enabled or composed.
`ActionHistory` (`make_environment(..., action_history_steps=N)`) adds the
last N commands to the state vector, as the policy sent them, newest first:
throttle and steering one step ago, then two steps ago, and so on, all zero
after reset. It wraps the other two, so under a delay the policy sees the
commands that have not reached the wheels yet; a real car's controller knows
what it sent, so the values need no sensor. The 2N values go in just before
the time-left feature, which stays last. Vector observations only (no camera).
`BoxPushSettings.privileged_critic_inputs` adds 14 values only the simulator
knows (`box_push.PRIVILEGED_INPUTS`: the true box position in the car's frame
and from the target, its yaw as sin and cos of 4x the angle, its velocity,
bumper contact, whether it fits the zone, and the success hold count as a
fraction) after the target and before anything `ActionHistory` inserts, so
`privileged_input_slice(settings)` gives the same range with or without the
history. They are for a critic only: `box_push_policy.PrivilegedCriticPolicy`
zeroes them before its actor, so the driving policy uses what the car senses.

Physics mismatch is evaluated on the same task by scaling box mass and ground,
tire, and box friction at model construction.
The box-floor sliding coefficient defaults to `0.35` (a light carton on a
smooth hard floor); tire friction remains higher to preserve car traction.
Change `BoxPushSettings.box_floor_friction` to explore a different surface.

## Training

Install the existing project dependencies (`mujoco`, `gymnasium`,
`stable-baselines3[extra]`, and `tensorboard`), then run five independent seeds:

```powershell
0..4 | ForEach-Object {
    python train_box_push.py --seed $_ --output "models\box_push_seed_$_.zip"
}
```

By default, each run spends 250,000 steps in the easy stage and the remaining
steps in randomized starts. `--easy-steps`, `--timesteps`, `--num-envs`,
`--target-x`, `--target-y`, `--success-radius`, `--success-hold-steps`,
`--max-steps`, `--frame-skip`, `--max-box-speed`, `--latency-steps`,
`--noise-std`, `--box-mass-scale`, and `--friction-scale` are configurable. PPO
collects full rollout batches, so the actual count can exceed the requested
budget; the config records both counts and the actual steps in each stage.
Command-line defaults are read from `BoxPushSettings`, so they cannot drift
from the environment, and the saved config records every setting of the
randomized stage under `settings`, including those with no command-line option.
`--box-floor-friction` adjusts the carton/floor sliding coefficient; keep it the
same for training and evaluation runs being compared.
The speed and event penalties are configurable with `--car-speed-limit`,
`--car-speed-penalty-per-second`, `--target-overshoot-penalty`, and
`--uncontrolled-box-penalty`. PPO uses `gamma = 0.999`: at 100 control steps
per second, `0.99` looks only about 1 s ahead, while `0.999` looks about 10 s
ahead, longer than an episode. PPO also uses a small entropy bonus
(`ent_coef = 0.005`) to keep exploring: with `0` and no time feature, a policy
learned to reverse away from the box after its first update and never
returned.
Use the same `--max-box-speed` setting for training and evaluation when
comparing policies.
`--resume-from` continues a checkpoint with its environment streams restarted
from `--seed`; a different `--seed` branches the run. `--stop-at-steps` ends
such a branch early while the learning-rate and curriculum schedules still run
to `--timesteps`. `--throttle-noise-cap` and `--steer-noise-cap` hold each
action's learned noise (the policy's standard deviation) at or below a value
from `--throttle-noise-cap-from-steps` and `--steer-noise-cap-from-steps` on,
lowering it before each rollout; an action without a cap keeps its learned
noise, and deterministic actions don't use either. The saved config records
the step each cap first applied and the final noise of each action.
`--action-history N` trains with `ActionHistory`; give N steps of 10 ms that
cover the largest delay. Resumed from a checkpoint trained without it, the
script first saves a widened copy beside the run
(`<output stem>_widened_start.zip`): the first actor and critic layers get a
zero weight for each new input, and the optimizer's running moments zeros in
the same places, so training starts from exactly the old policy. The script
stops if the copy's action means or values differ from the checkpoint's by
more than 1e-5; the config records `action_history_steps` and `widened_start`.
Evaluate (`evaluate_box_push.py --action-history N`) and watch
(`watch_box_push.py --action-history N`, which also takes `--latency-steps`)
such a model with the same N. `evaluate_box_push.py --random-start-seed-base`
picks another set of random starts than the default (reset seeds from
3,000,000).
`--alignment-reward-scale` (training episodes only, default 0 = off) pays this
much per metre the box's sideways offset from the target shrinks during a
controlled push with recent bumper contact, and charges as much per metre it
grows at any time, so an episode earns at most its start offset times the
scale.
`teach_box_push.py` trains a policy by imitation instead (reward analysis doc,
"Toward 100% with no delay"). `box_push_teacher.py` is a scripted driver that
reads the true box pose and decides from the current state alone: it backs off
along the line through the box centre when the bumper meets the box more than
3 cm off centre or 0.3 rad askew (at most 0.19 m, under the 0.2 m leave cut),
drives back onto that line, pushes while steering toward the target and the
box centre, and stops once the box fits the zone with a margin. It solves 996
of 1,000 random starts. The script runs DAgger: the teacher drives the first
round; in each later round the student drives (half the episodes with 0.05
action noise), the teacher labels every second state it reaches, and the
student's mean command is refitted to all labels so far (absolute error,
throttle x4; `--loss mse` fits the mean instead, which left the first
student stuck pressing on the box where the teacher switches between pushing
and backing off). The student is a `PrivilegedCriticPolicy` with 256x256 ReLU
layers and an input scale fixed from the teacher's states (stored in the
model, so `model.predict` needs nothing extra); its critic is left untrained.
Its log records each round's success with and without noise and how often the
student's throttle direction agrees with the teacher's. The student reads the
same 42 inputs as the PPO-trained cars; evaluate and watch it with
`--hide-time-left`. `--critic-inputs` adds the critic-only values (ignored by
the actor) for PPO fine-tuning with `train_box_push.py --resume-from <model>
--privileged-critic --hide-time-left --freeze-actor-steps N`: until N steps
only the critic trains, on GAE lambda 1 targets (`--freeze-actor-gae-lambda`),
so the first PPO updates don't follow an untrained critic. Such a model is
evaluated and watched with `--privileged-critic --hide-time-left`.
The sensor is configurable with `--lidar-num-rays`, `--lidar-max-range`, and
`--lidar-noise-std`. Policies trained with the previous direct box-pose
observation are incompatible and must not be evaluated in this sensor setup.

## Evaluation protocol

Every variant must use at least five independently trained seeds, the same
20 fixed starts, and the same tuning runs and timesteps. Evaluate nominal,
latency, noise, and mismatch conditions separately against those exact starts.
Use equal tuning budgets for every condition and keep the seeds, PPO settings,
and training budgets fixed. The evaluator refuses fewer than five models and
requires the tuning budget to be recorded.

Train each variant with the same five seeds, PPO settings, and total step budget;
then evaluate all variants with the same five model files and tuning budget.
Example evaluation commands:

```powershell
python evaluate_box_push.py --variant nominal --models models\box_push_seed_0.zip models\box_push_seed_1.zip models\box_push_seed_2.zip models\box_push_seed_3.zip models\box_push_seed_4.zip --tuning-runs 5 --tuning-timesteps 1500000 --output results\nominal.json
python evaluate_box_push.py --variant latency --latency-steps 2 --models models\box_push_seed_0.zip models\box_push_seed_1.zip models\box_push_seed_2.zip models\box_push_seed_3.zip models\box_push_seed_4.zip --tuning-runs 5 --tuning-timesteps 1500000 --output results\latency.json
python evaluate_box_push.py --variant noise --noise-std 0.05 --models models\box_push_seed_0.zip models\box_push_seed_1.zip models\box_push_seed_2.zip models\box_push_seed_3.zip models\box_push_seed_4.zip --tuning-runs 5 --tuning-timesteps 1500000 --output results\noise.json
python evaluate_box_push.py --variant mismatch --box-mass-scale 1.5 --friction-scale 0.7 --models models\box_push_seed_0.zip models\box_push_seed_1.zip models\box_push_seed_2.zip models\box_push_seed_3.zip models\box_push_seed_4.zip --tuning-runs 5 --tuning-timesteps 1500000 --output results\mismatch.json
```

Each run reports the mean and standard deviation across training seeds for
success rate, return, and successful completion time; writes all successes and
failures to JSON and CSV; and draws a start-pose success heat map as SVG. Do not
filter failed episodes from the reported success rates or failure table.

## First experiment results (2026-11-26)

Five nominal policies were trained with seeds `0` through `4`, eight
environments, and the same PPO settings. Each requested 1,500,000 steps; PPO's
complete rollout batches produced 1,507,328 actual steps per seed (253,952 easy
stage and 1,253,376 randomized stage). The training configs beside each model
record the actual counts and PPO arguments.

Each condition below evaluates the five policies on the same 20 fixed starts
(100 episodes per condition). Values are mean ± sample standard deviation over
the five per-seed results; success-time statistics use successful episodes.

| Evaluation condition | Success rate | Episode return | Success time (s) | Failures |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 13.0% ± 5.7 pp | -5.070 ± 1.220 | 0.718 ± 0.107 | 87/100 |
| 2-step action latency | 16.0% ± 2.2 pp | -4.740 ± 0.577 | 1.343 ± 0.739 | 84/100 |
| Action noise, std 0.05 | 15.0% ± 7.9 pp | -4.754 ± 1.494 | 0.773 ± 0.195 | 85/100 |
| Mass ×1.5, friction ×0.7 | 11.0% ± 4.2 pp | -5.834 ± 0.812 | 1.380 ± 0.827 | 89/100 |

All 345 failures were timeouts. Successes in the nominal heat map were
concentrated at zero lateral start offset; inspect the per-start maps rather
than treating the aggregate rate as uniform performance.

### Results and failure data

- [Failure-only ledger (345 episodes)](results/failures.csv)
- Per-condition report, episode CSV, and heat map:
  [nominal](results/nominal.json), [episodes](results/nominal.csv),
  [heat map](results/nominal.svg);
  [latency](results/latency.json), [episodes](results/latency.csv),
  [heat map](results/latency.svg);
  [noise](results/noise.json), [episodes](results/noise.csv),
  [heat map](results/noise.svg);
  [mismatch](results/mismatch.json), [episodes](results/mismatch.csv),
  [heat map](results/mismatch.svg).

## Second experiment: LiDAR and carton friction (2026-11-26)

Five nominal policies were retrained with seeds `0` through `4`, eight
environments, and the same PPO settings and step budgets as the first
experiment. Each requested 1,500,000 steps and completed 1,507,328 actual steps
(253,952 easy-stage and 1,253,376 randomized-stage). The box-floor friction
coefficient was `0.35`. The policy observation used a 32-ray, 360-degree
range-only LiDAR with 4 m maximum range and 0.01 m seeded range noise; box pose
was not provided directly.

All five policies were evaluated on the same 20 fixed starts (100 episodes).
Values are mean ± sample standard deviation over the five seeds:

| Evaluation condition | Success rate | Episode return | Success time (s) | Failures |
| --- | ---: | ---: | ---: | ---: |
| Nominal, LiDAR and carton friction | 10.0% ± 0.0 pp | -35.983 ± 1.408 | 0.602 ± 0.006 | 90/100 |

All 90 failures were timeouts. Results include all episodes; the JSON report
also has a dedicated `failures` list.

- [Evaluation report](results/lidar_carton035.json)
- [All 100 episode records](results/lidar_carton035.csv)
- [Fixed-start heat map](results/lidar_carton035.svg)
- Each seed's policy and training config:
  `models/box_push_lidar_carton035_seed_0.zip` through
  `models/box_push_lidar_carton035_seed_4.zip` and matching `_config.json` files.

## Third experiment: LiDAR, carton friction, and event penalties (2026-11-27)

Five policies were trained with seeds `0` through `4` and the same PPO settings
and budgets. Each completed 1,507,328 steps. This run used the same 0.35
box-floor friction and LiDAR settings as the second experiment, plus a 1 m/s
car-speed limit, speed penalty weight `1.0`, contact-loss penalty `1.0`, and
target-overshoot penalty `2.0`.

The five policies were evaluated on the same 20 fixed starts (100 episodes):

| Evaluation condition | Success rate | Episode return | Success time (s) | Failures |
| --- | ---: | ---: | ---: | ---: |
| LiDAR, carton friction, and penalties | 12.0% ± 4.5 pp | -41.215 ± 6.267 | 0.998 ± 0.868 | 88/100 |

All 88 failures were timeouts.

These policies and results predate the stricter `0.5 m/s` box speed limit,
contact-gated positive target progress, and full-footprint square-zone success
rule described above. They do not validate or reflect those corrections and
must be retrained before drawing conclusions about them.

- [Evaluation report](results/lidar_carton035_rewardv2.json)
- [All 100 episode records](results/lidar_carton035_rewardv2.csv)
- [Fixed-start heat map](results/lidar_carton035_rewardv2.svg)
- Each seed's policy and training config:
  `models/box_push_lidar_carton035_rewardv2_seed_0.zip` through
  `models/box_push_lidar_carton035_rewardv2_seed_4.zip` and matching
  `_config.json` files.

### Interpretation and limitations

The first-experiment results above were collected before ground-level/speed
success constraints, carton-floor friction, and LiDAR observations were added.
They describe the earlier center-only success rule with direct box-pose
observations and are not directly comparable with the later experiments.

None of the experiments solves the task reliably. The second experiment had
10% success and the third had 12%; this small difference is not evidence that
the new penalties improve performance. Returns are also affected by the changed
reward function. In particular, the third experiment used the earlier
center-only success check and weaker speed/contact penalties. The first
experiment's latency, noise, and mismatch
evaluations apply perturbations to the same nominal-trained policies; they are
robustness checks, not results from separately trained variants. PPO settings,
seeds, and training budgets were held constant, but no hyperparameter search
or variant-specific tuning was performed. The `tuning_effort` values in the
evaluation JSON are declared protocol metadata, not evidence that a tuning
search was run. A fair comparison of separately tuned variants remains
outstanding.
