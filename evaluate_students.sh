#!/bin/sh
# Every check of the five teacher-student models (models/box_push_student_seed_10..14.zip).
# Run from Git Bash, or from PowerShell with: bash evaluate_students.sh
#   1. The protocol: the 20 fixed starts with no delay, a 20 ms delay, action noise and the heavier box,
#      and the 100 random starts.
#   2. Control delay: 10 to 100 ms on the 20 fixed starts, 50 and 100 ms on the 100 random starts.
#   3. 1,000 new random starts (reset seeds from 10,000,000) for each final student and for its
#      first-round checkpoint, taught on the teacher's own drives only (evaluate_student.py).
#   4. The same 1,000 new starts for each final student with a 20, 50, 100 and 200 ms control delay,
#      and the 20 fixed and 100 random starts alone at 150 and 300 ms.
cd "$(dirname "$0")" || exit 1
MODELS="models/box_push_student_seed_10.zip models/box_push_student_seed_11.zip models/box_push_student_seed_12.zip models/box_push_student_seed_13.zip models/box_push_student_seed_14.zip"
STEPS=$(python -c "import json; print(round(sum(json.load(open(f'models/box_push_student_seed_{s}_config.json'))['teaching_env_steps'] for s in range(10, 15)) / 5))")
echo "teaching env steps per run (mean): $STEPS"
COMMON="--models $MODELS --tuning-runs 5 --tuning-timesteps $STEPS --hide-time-left --target-overshoot-penalty 0"
python evaluate_box_push.py --variant nominal $COMMON --output results/box_push_student_5seeds_nominal.json
python evaluate_box_push.py --variant latency --latency-steps 2 $COMMON --output results/box_push_student_5seeds_latency.json
python evaluate_box_push.py --variant noise --noise-std 0.05 $COMMON --output results/box_push_student_5seeds_noise.json
python evaluate_box_push.py --variant mismatch --box-mass-scale 1.5 --friction-scale 0.7 $COMMON --output results/box_push_student_5seeds_mismatch.json
python evaluate_box_push.py --variant nominal --random-starts 100 $COMMON --output results/box_push_student_5seeds_random100.json
for n in 1 3 4 5 6 8 10; do
  python evaluate_box_push.py --variant latency --latency-steps $n $COMMON --output results/box_push_student_5seeds_latency$n.json
done
for n in 5 10; do
  python evaluate_box_push.py --variant latency --latency-steps $n --random-starts 100 $COMMON --output results/box_push_student_5seeds_random100_latency$n.json
done
for s in 10 11 12 13 14; do
  echo "== seed $s final"; python evaluate_student.py models/box_push_student_seed_$s.zip $s 1000 results/box_push_student_seed_${s}_new1000.json 4
  echo "== seed $s round 0 (teacher data only)"; python evaluate_student.py runs/box_push_student/seed_$s/checkpoints/box_push_student_seed_${s}_round_0.zip $s 1000 results/box_push_student_seed_${s}_round0_new1000.json 4
done
for n in 2 5 10 20; do
  for s in 10 11 12 13 14; do
    echo "== seed $s final, $((n * 10)) ms delay"; python evaluate_student.py models/box_push_student_seed_$s.zip $s 1000 results/box_push_student_seed_${s}_new1000_latency$n.json 4 --latency-steps $n
  done
done
for n in 15 30; do
  for s in 10 11 12 13 14; do
    echo "== seed $s final, $((n * 10)) ms delay, fixed and 100 random starts"; python evaluate_student.py models/box_push_student_seed_$s.zip $s 0 results/box_push_student_seed_${s}_latency$n.json 4 --latency-steps $n
  done
done
echo "all evaluations done"
