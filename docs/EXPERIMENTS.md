# Experiments and detailed results

The [README](../README.md) summarises the project. This document holds the full
results behind it: every check of the robot and car policies, the failure
analyses, the model picks, the PPO baseline and how each result file was
made. [`BOX_PUSH_SPEC.md`](../BOX_PUSH_SPEC.md) has the full environment
specification and the earliest experiments.

## Contents

- [Conventions](#conventions)
- [Mecanum robot students](#mecanum-robot-students)
- [Model picks](#model-picks)
- [Steered car: teacher–student models](#steered-car-teacherstudent-models)
- [Teacher–student training details](#teacherstudent-training-details)
- [PPO baseline](#ppo-baseline)
- [Evaluation and result files](#evaluation-and-result-files)

## Conventions

All numbers are success rates in percent, with deterministic actions. A start
succeeds when the whole box ends inside the zone and stays there, nearly still,
for 0.5 s, within 15 s. The 20 fixed test starts put the box 0.35 m before the
target and the vehicle behind it, offset −44 to 44 mm sideways and turned −0.25
to 0.25 rad. Random starts come from the training range, the same ones for every
model. A 10 ms delay applies every action one control step late. A five-seed
set passes when no seed is below 20% and the median is at least 50%.

## Mecanum robot students

Two sets of five students (seeds 10–14) drive the robot. One was taught for
the kit's plain TT motors, whose commands set the motor voltages; the other
for TT motors with encoders, whose commands are speeds that a controller on
the robot holds for each wheel ([`BOX_PUSH_SPEC.md`](../BOX_PUSH_SPEC.md)). Each student was tested
on 3,940 starts, and each encoder student on 360 more with coarser encoders.
Unless a row changes them, the conditions are those they were taught in: each
motor's gain within ±15% and its friction within ±30% of nominal, a 10 Hz
spinning lidar capped at 0.6 m with 1 cm noise, and noise on position (3 mm),
heading, speeds and turn rate. The delay rows use 300 new starts plus the 20
fixed and 100 random ones; the rows below them use those 120 alone. Success is
the mean over the seeds, with the worst seed in brackets where it differs.
Times are the median of the seeds' median times on the 100 random starts.

| Check | Starts per seed | Plain motors: success | Time (s) | Encoder motors: success | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| As taught: 1,000 new starts with the 20 fixed and 100 random | 1,120 | 99.96 (99.8) | 3.6 | 99.96 (99.8) | 2.8 |
| 20 ms delay | 420 | 100 | 3.5 | 99.95 (99.8) | 2.8 |
| 50 ms delay | 420 | 100 | 3.5 | 100 | 2.8 |
| 100 ms delay | 420 | 99.95 (99.8) | 3.5 | 99.95 (99.8) | 2.9 |
| Ideal sensors and motors | 120 | 100 | 3.2 | 100 | 2.6 |
| Sensor noise ×3 (lidar ×2) | 120 | 99.5 (98.3) | 6.4 | 100 | 4.4 |
| Action noise 0.05 | 120 | 100 | 3.7 | 100 | 3.8 |
| Motor friction ×1.5 | 120 | 100 | 5.1 | 100 | 2.8 |
| Motor friction ×2 | 120 | 98.7 (98.3) | 7.1 | 100 | 3.0 |
| Battery at 80% of 6 V | 120 | 100 | 5.1 | 100 | 2.8 |
| Battery at 125% of 6 V | 120 | 100 | 2.8 | 100 | 2.7 |
| Battery at 140% of 6 V | 120 | 100 | 2.5 | 100 | 2.8 |
| Motors within ±30% | 120 | 100 | 3.7 | 100 | 2.8 |
| Bumper friction 0.35 | 120 | 99.7 (99.2) | 3.5 | 100 | 2.8 |
| Bumper friction 1.0 | 120 | 100 | 3.8 | 100 | 2.8 |
| Heavier box, slipperier floor | 120 | 100 | 3.8 | 100 | 2.8 |
| Lidar spinning clockwise | 120 | 100 | 3.6 | 100 | 2.7 |
| Encoders with 144 counts a wheel turn | 120 | — | — | 100 | 2.8 |
| Encoders with 40 counts a wheel turn | 120 | — | — | 100 | 2.8 |
| Encoders with 20 counts a wheel turn | 120 | — | — | 100 | 2.9 |

With plain motors:

- The 3 misses as taught and with a delay are all seed 12's. Each started near
  the target with the box close to the 10 cm side limit, and the box ended
  past or beside the zone.
- Sensor noise slows the robot before it costs successes. Tripling only the
  position noise, from 3 mm to 1 cm, raises the median time from 3.5–3.7 s
  to 5.9 s (seeds 11 and 14, 100% success). Tripling the heading, speed or
  turn-rate noise alone adds 0.1–0.4 s, and doubling the lidar noise nothing.
- Motor friction does the same: at 1.5× (a dead zone near 22% of full
  command) every start still succeeds, in a median 5.1 s. The 8 misses at 2×
  are all stalls with the box just short of the stop point.
- The students cope with the motors getting 80–140% of 6 V: lower is slower,
  higher is faster.

With encoder motors:

- The robot is faster in all but two rows, because each wheel turns at the
  speed asked for, with no dead zone. On the 100 random starts, seed 11's
  student first has the box at rest in the zone after 2.1 s, against 2.75 s
  with plain motors, and then holds it there the 0.5 s without a restart,
  where the plain one restarts the hold 3 times (medians).
- Motor friction, the battery and motor spread barely matter, since the speed
  loop makes up for them: the time stays at 2.7–3.0 s, where with plain motors
  it ranges from 2.5 to 7.1 s. The plain motors are faster only at 140% of
  6 V, which speeds them up but not the set speeds. Tripled sensor noise still
  slows the robot, to 4.4 s, but costs no start. Tripling the position noise
  alone adds 0.9–1.0 s and the speed noise alone 0.6–0.7 s (seeds 11 and 14),
  though the teacher ignores the measured speeds with encoder motors: the
  students use them anyway.
- Action noise is the other exception (3.8 s against 2.8 s). The robot reaches
  the zone as fast, but small noisy commands, which the plain motors' dead
  zone absorbs, now turn the wheels and nudge the box, so the hold restarts
  about 9 times (seed 11).
- Of the 4 misses in 21,500 starts, 3 are seed 13's on two similar starts near
  the zone's side, with the robot turned 0.27 rad against the box. It stops
  with the box's centre in the zone but the box turned 0.3–0.43 rad, a corner
  2–3 mm over the zone's edge. The fourth, seed 12's with a 100 ms delay,
  keeps sending forward commands of 0.01–0.06 after the box is in place:
  plain motors would not move, but the wheels creep at 4–24 mm/s and push the
  box out of the zone.
- Coarser encoders cost little here: with 144, 40 or 20 counts per wheel turn
  every start still succeeds, in 2.8–2.9 s. The wheel speed gets rougher,
  though. Driving at 0.15 m/s it varies by 0.9, 8 and 15 mm/s (standard
  deviation; 0.3 mm/s at 576 counts), and a step to 0.04 m/s overshoots by
  12%, 72% and 152%. The simulated encoders also always know which way the
  wheel turns, which a single slot sensor on a 20-slot disc cannot.

## Model picks

### Real robot

The real robot is the mecanum kit, so the car's picks below are moot. Its TT
motors will get encoders, so the suggested first try is seed 11's encoder
student, `models/box_push_mecanum_encoder_student_seed_11.zip`. It missed none
of its 4,300 test starts, as did seeds 10 and 14 (seed 12 missed 1, seed 13
3); it was picked after the results were in, to match the plain-motor pick.
Without encoders, the plain-motor student of seed 11,
`models/box_push_mecanum_student_seed_11.zip`, missed once in its 3,940 starts
(seeds 10, 13 and 14 two or three times, seed 12 seven). The model's
dimensions, motors and speed loop are estimates, though: measure the assembled
robot, update the model, then re-teach all five and pick again. No model has
run on the robot yet.

### Steered car

Seed 12's delay-trained PPO checkpoint,
`models/box_push_ft26_delay_seed_12_best.zip`, was picked for the car on
Dec 14. It succeeds on 79–82% of 100 new random starts with up to 30 ms of
delay, and on 35% at 50 ms ("Seed 12's PPO candidates" below). The students
succeed far more often, on other starts drawn the same way. Seed 14's student,
`models/box_push_student_seed_14.zip`, is the suggested replacement: 99.4% of
the 1,000 new starts, and 100% of the 100 random starts at both 50 and 100 ms.
On the 1,000 new starts, seed 12's student, `models/box_push_student_seed_12.zip`,
misses exactly as many starts as seed 14's at 0, 20 and 50 ms, and fewer at
100 ms (5 against 15) and 200 ms (36 against 57; p ≈ 0.02 each, start by
start, though seed 12 was singled out after the results were in).
No model has run on the real car yet.

## Steered car: teacher–student models

### Against PPO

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

### By seed

| Check | Seed 10 | Seed 11 | Seed 12 | Seed 13 | Seed 14 | Mean | Median | Worst | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 20 fixed starts, every delay tested from 0 to 100 ms | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | yes |
| 20 fixed starts, action noise 0.05 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | yes |
| 20 fixed starts, box mass ×1.5, friction ×0.7 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | yes |
| 100 random starts | 98 | 100 | 99 | 99 | 100 | 99.2 | 99 | 98 | yes |
| 100 random starts, 50 ms delay | 100 | 100 | 99 | 99 | 100 | 99.6 | 100 | 99 | yes |
| 100 random starts, 100 ms delay | 97 | 99 | 99 | 97 | 100 | 98.4 | 99 | 97 | yes |
| 1,000 new random starts | 98.7 | 98.9 | 99.4 | 99.5 | 99.4 | 99.2 | 99.4 | 98.7 | yes |
| 1,000 new random starts, 20 ms delay | 98.7 | 99.2 | 99.2 | 99.4 | 99.2 | 99.1 | 99.2 | 98.7 | yes |
| 1,000 new random starts, 50 ms delay | 98.8 | 99.3 | 99.3 | 99.4 | 99.3 | 99.2 | 99.3 | 98.8 | yes |
| 1,000 new random starts, 100 ms delay | 97.4 | 98.9 | 99.5 | 99.3 | 98.5 | 98.7 | 98.9 | 97.4 | yes |
| 1,000 new random starts, 200 ms delay | 90.0 | 96.3 | 96.4 | 93.5 | 94.3 | 94.1 | 94.3 | 90.0 | yes |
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
- On the 1,000 new starts, a 20 or 50 ms delay changes nothing: start by
  start, as many starts are gained as lost (31 of each over the two delays and
  five seeds). At 100 ms the five seeds solve 98.7%; seeds 10 and 14 lose 1.3
  and 0.9 points, the other three 0.2 points or less. At 200 ms they solve
  94.1%. On the 20 fixed and the 100 random starts they solve 100% and 98% at
  150 ms, and 79% and 85% at 300 ms. Successes take a median 6.1–6.3 s at
  100 ms and 6.7–7.0 s at 200 ms.
- The misses a delay adds are mostly slow drives, not stuck ones. The car
  backs off and re-approaches several times before it pushes, and the box is
  still on its way when the 15 s run out. With the delay the car backs off
  further than the teacher's 19 cm: in 258 of the 295 misses at 200 ms it got
  more than 20 cm from the box (median 28 cm). Given 30 s instead of 15, 31 of
  the 64 misses at 100 ms and 201 of the 295 at 200 ms succeed (a one-off
  check, not in the repository).

## Teacher–student training details

### Steered car

The teacher, `box_push_teacher.py`, is a scripted driver that reads the
simulator's true box pose, so it runs only in simulation. It drives up to the
box and pushes it toward the target. When the bumper meets the box more than
3 cm off centre or more than 0.3 rad askew, it backs off by up to 19 cm, lines
up behind the box again and drives back up to it. It stops once the box fits
the zone with a margin. Its command depends only on the current state, so it
can say what it would do in any state a student reaches.

`teach_box_push.py` copies this driving into a policy that reads only the 42
inputs (README, [The task](../README.md#the-task)), by DAgger (Ross et al., 2011):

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

### Mecanum robot

The robot's teacher, `box_push_mecanum_teacher.py`, also reads the true box
pose and has no memory, but it drives sideways instead of reversing in loops.
It pushes only while the bumper touches the box within 3 cm of the box's
centre and 0.25 rad of square. While pushing it drives forward, turns toward
the target and slides sideways to keep the box centred. Otherwise it lines up
on the line through the box's centre, square to the face nearest the target.
While it is more than 1.5 cm off that line or 0.125 rad askew, it holds up to
3 cm back from the box, backing off first if it was touching, and then closes
in. It sets speeds with feedback on the robot's measured speeds, which the
students also see. It solves all 1,000 new starts, in a median 3.3 s.

The students are taught as the car's are, with `--vehicle mecanum` and
forward errors weighted 4×, but every episode runs on a different robot:

- each motor's gain within ±15% and its friction within ±30% of nominal;
- a lidar spinning at 10 Hz with 1 cm noise, its readings capped at 0.6 m;
- noise on position (3 mm), heading (0.02 rad), speeds (0.03 m/s) and turn
  rate (0.05 rad/s).

The teacher still labels from the true state. Each seed took about 0.88M
simulation steps and 5–7 minutes:

```powershell
foreach ($s in 10..14) {
  python teach_box_push.py --seed $s --vehicle mecanum `
    --motor-spread 0.15 --motor-friction-spread 0.3 `
    --lidar-scan-rate 10 --lidar-max-range 0.6 --lidar-noise 0.01 `
    --pose-noise 0.003 --heading-noise 0.02 --speed-noise 0.03 --turn-rate-noise 0.05 `
    --log-dir runs\box_push_mecanum_student --output models\box_push_mecanum_student_seed_$s.zip
}
```

The encoder students were taught the same way with `--wheel-control speed`,
into `models\box_push_mecanum_encoder_student_seed_N.zip` and
`runs\box_push_mecanum_encoder_student`. Their actions are speeds, which the
robot's controller holds (`BOX_PUSH_SPEC.md`, "Real robot: mecanum kit"), so
the teacher gives its planned speeds without feedback. It then solves all
1,000 new starts in a median 2.6 s, and 999–1,000 with doubled motor
friction, a weak battery or motors 30% apart. Each seed took about 0.78M
simulation steps and 5.5 minutes.

## PPO baseline

Seeds 10–14 were trained in four stages (see [Training recipe](#training-recipe) below).

### By seed and control delay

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

### Which control the delay hurts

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

### Seed 12's PPO candidates for the real car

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
control loop under about 30 ms (see the README's [Limitations](../README.md#limitations)).

### Reward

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

### Training recipe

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

### Limitations of the baseline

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

## Evaluation and result files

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
and N new random starts, with an optional delay of M × 10 ms
(`--latency-steps M`), and lists every miss with its start:

```powershell
python evaluate_student.py models\box_push_student_seed_14.zip 14 1000 results\box_push_student_seed_14_new1000.json
python evaluate_student.py models\box_push_student_seed_14.zip 14 1000 results\box_push_student_seed_14_new1000_latency5.json --latency-steps 5
```

`evaluate_mecanum_students.sh` checks the robot's students: from PowerShell,
`bash evaluate_mecanum_students.sh` for the plain-motor students and
`bash evaluate_mecanum_students.sh box_push_mecanum_encoder_student` for the
encoder ones. Every run passes `--as-taught`, so the test robot varies as in
teaching. From there `--set FIELD=VALUE` changes any
`BoxPushSettings` field, and `--action-noise STD` adds noise to the commands:

```powershell
python evaluate_student.py models\box_push_mecanum_student_seed_14.zip 14 1000 results\box_push_mecanum_student_seed_14_new1000.json 4 --as-taught
python evaluate_student.py models\box_push_mecanum_student_seed_14.zip 14 0 results\box_push_mecanum_student_seed_14_friction2.json 4 --as-taught --set motor_friction_scale=2
```

Their results are in `results\box_push_mecanum_student_seed_N_<check>.json`:
`new1000`, `new300_latencyM` (M = 2, 5 or 10) and, on the 20 fixed and 100
random starts alone, `ideal`, `sensors3`, `noise`, `friction1.5`, `friction2`,
`voltage0.8`, `voltage1.25`, `voltage1.4`, `spread30`, `bumper0.35`,
`bumper1.0`, `mismatch` and `clockwise`. For seeds 11 and 14, `pose3`,
`heading3`, `speed3` and `turn3` triple one sensor's noise each, and `lidar2`
doubles the lidar's. The encoder students' results are in
`results\box_push_mecanum_encoder_student_seed_N_<check>.json`, with the same
checks plus `encoder144`, `encoder40` and `encoder20`, encoders with that many
counts per wheel revolution instead of 576.

Each `evaluate_box_push.py` run writes a JSON file (summary, each seed, every
episode), a CSV of the episodes and, for the fixed starts, an SVG heat map.
The five-seed tables come from `results\<run name>_5seeds_<check>.json`, where
the students' run name is `box_push_student`: `nominal`, `latency1`, `latency`
(20 ms), `latency3`, `latency4`, `latency5`, `latency6`, `latency8` and
`latency10` (above 30 ms for the students and the 6M and 8M sets only),
`random100`, `noise` and `mismatch`, and for the students also
`random100_latency5` and `random100_latency10`. The 1,000 new starts are in
`results\box_push_student_seed_N_new1000.json`, and for the first-round
checkpoints in `results\box_push_student_seed_N_round0_new1000.json`. With a
delay of M × 10 ms they are in `results\box_push_student_seed_N_new1000_latencyM.json`
(M = 2, 5, 10 or 20), and the fixed and 100 random starts alone at 150 and
300 ms are in `results\box_push_student_seed_N_latency15.json` and
`results\box_push_student_seed_N_latency30.json`.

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
