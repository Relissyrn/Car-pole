#!/bin/sh
# Every check of five mecanum-robot students, models/PREFIX_seed_10..14.zip. PREFIX, the first
# argument, is box_push_mecanum_student (plain TT motors, the default) or
# box_push_mecanum_encoder_student (encoder motors, taught with --wheel-control speed); results go
# to results/PREFIX_seed_N_<check>.json. Run from Git Bash, or from PowerShell with:
#   bash evaluate_mecanum_students.sh [PREFIX]
# Every run uses the conditions the students were taught in (--as-taught: each motor's gain within
# 15% and friction within 30% of nominal, a 10 Hz spinning lidar capped at 0.6 m with 1 cm noise,
# noisy pose and speeds) unless its line changes them:
#   1. 1,000 new random starts per student (reset seeds from 10,000,000), with the 20 fixed and
#      100 standard random starts.
#   2. Control delay of 20, 50 and 100 ms on 300 new starts.
#   3. Conditions outside the teaching range on the 20 fixed and 100 standard random starts:
#      ideal sensors and motors, 3x the taught sensor noise (2x the lidar's), action noise, motor
#      friction x1.5 and x2, the battery at 80%, 125% and 140% of the motors' 6 V rating, motors
#      within 30%, bumper friction 0.35 and 1.0, a heavier box on a slipperier floor, a lidar
#      spinning the other way and, for encoder students, encoders with 144, 40 and 20 counts per
#      wheel revolution instead of 576 (one channel's rising edges; a 20-slot disc on the wheel,
#      both edges or rising only, though such discs usually cannot tell the direction).
#   4. Each sensor's noise tripled alone (the lidar's doubled), seeds 11 and 14.
cd "$(dirname "$0")" || exit 1
PREFIX=${1:-box_push_mecanum_student}
for s in 10 11 12 13 14; do
  M=models/${PREFIX}_seed_$s.zip
  OUT=results/${PREFIX}_seed_$s
  echo "== seed $s, as taught, 1,000 new starts"
  python evaluate_student.py $M $s 1000 ${OUT}_new1000.json 4 --as-taught
  for n in 2 5 10; do
    echo "== seed $s, $((n * 10)) ms delay"
    python evaluate_student.py $M $s 300 ${OUT}_new300_latency$n.json 4 --as-taught --latency-steps $n
  done
  echo "== seed $s, ideal sensors and motors"
  python evaluate_student.py $M $s 0 ${OUT}_ideal.json 4 --as-taught --set motor_spread=0 \
    --set motor_friction_spread=0 --set lidar_scan_rate_hz=0 --set lidar_noise_std=0.002 \
    --set pose_noise_std=0 --set heading_noise_std=0 --set speed_noise_std=0 --set turn_rate_noise_std=0
  echo "== seed $s, sensor noise about 3x the taught"
  python evaluate_student.py $M $s 0 ${OUT}_sensors3.json 4 --as-taught --set pose_noise_std=0.01 \
    --set heading_noise_std=0.05 --set speed_noise_std=0.1 --set turn_rate_noise_std=0.2 --set lidar_noise_std=0.02
  echo "== seed $s, action noise 0.05"
  python evaluate_student.py $M $s 0 ${OUT}_noise.json 4 --as-taught --action-noise 0.05
  for f in 1.5 2; do
    echo "== seed $s, motor friction x$f"
    python evaluate_student.py $M $s 0 ${OUT}_friction$f.json 4 --as-taught --set motor_friction_scale=$f
  done
  for v in 0.8 1.25 1.4; do
    echo "== seed $s, battery x$v"
    python evaluate_student.py $M $s 0 ${OUT}_voltage$v.json 4 --as-taught --set motor_voltage_scale=$v
  done
  echo "== seed $s, motors within 30%"
  python evaluate_student.py $M $s 0 ${OUT}_spread30.json 4 --as-taught --set motor_spread=0.3
  for b in 0.35 1.0; do
    echo "== seed $s, bumper friction $b"
    python evaluate_student.py $M $s 0 ${OUT}_bumper$b.json 4 --as-taught --set bumper_friction=$b
  done
  echo "== seed $s, heavier box, slipperier floor"
  python evaluate_student.py $M $s 0 ${OUT}_mismatch.json 4 --as-taught --set box_mass_scale=1.5 --set friction_scale=0.7
  echo "== seed $s, lidar spinning clockwise"
  python evaluate_student.py $M $s 0 ${OUT}_clockwise.json 4 --as-taught --set lidar_clockwise=true
  case "$PREFIX" in *encoder*)
    for c in 144 40 20; do
      echo "== seed $s, encoders with $c counts per wheel revolution"
      python evaluate_student.py $M $s 0 ${OUT}_encoder$c.json 4 --as-taught --set encoder_counts_per_rev=$c
    done
  esac
done
# 4. Which sensor's noise slows the robot: each tripled alone (the lidar's doubled), seeds 11 and 14.
for s in 11 14; do
  M=models/${PREFIX}_seed_$s.zip
  OUT=results/${PREFIX}_seed_$s
  echo "== seed $s, one sensor's noise x3"
  python evaluate_student.py $M $s 0 ${OUT}_pose3.json 4 --as-taught --set pose_noise_std=0.01
  python evaluate_student.py $M $s 0 ${OUT}_heading3.json 4 --as-taught --set heading_noise_std=0.05
  python evaluate_student.py $M $s 0 ${OUT}_speed3.json 4 --as-taught --set speed_noise_std=0.1
  python evaluate_student.py $M $s 0 ${OUT}_turn3.json 4 --as-taught --set turn_rate_noise_std=0.2
  python evaluate_student.py $M $s 0 ${OUT}_lidar2.json 4 --as-taught --set lidar_noise_std=0.02
done
echo "all evaluations done"
