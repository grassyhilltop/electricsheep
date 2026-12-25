#!/usr/bin/env bash
# The distillation pipeline on a GPU VM, one stage at a time, each logging to /content/out/status.log:
#   bash train/pipeline.sh speed | clips | grid | teacher | distill | pruned | eval | pack
# Run detached (cloud/cx.sh bg ...). Every stage is resumable: finished clips and teacher records are skipped.
# The keep-alive loop below must die with the stage (the EXIT trap), and `wait` must name its jobs: a bare `wait`
# would wait on the keep-alive loop forever and hold the VM's idle timer back.
set -uo pipefail
ES=${ES:-/content/es}; OUT=/content/out; DATA=/content/data; mkdir -p "$OUT" "$DATA"
log() { echo "$(date -u +%FT%TZ) pipe: $*" >> "$OUT/status.log"; }
beat() { while true; do touch /content/heartbeat; sleep 120; done; }      # a working VM is not idle
beat & BEAT=$!; trap 'kill $BEAT 2>/dev/null' EXIT
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
P_TEACH=${P_TEACH:-$(( MEM > 60000 ? 6 : (MEM > 30000 ? 4 : 2) ))}; P_CLIP=${P_CLIP:-$(( MEM > 60000 ? 4 : (MEM > 30000 ? 3 : 1) ))}
NCLIPS=${NCLIPS:-32}; FRAMES=${FRAMES:-41}; TFRAMES=${TFRAMES:-37}; STYLES=${STYLES:-anime,pixar,comic,clay}
HOLD=${HOLD:-clip_000,clip_001}; ITERS=${ITERS:-4000}
L16=${L16:-0,1,2,3,5,7,9,11,13,15,17,19,21,23,25,27}
TDIR=${TDIR:-$DATA/teacher}; LNAME=${LNAME:-full}     # teacher records and the adapter's name: a second run can sit beside the first
cd "$ES"
case ${1:-} in
  speed)
    log "speed start"
    python3 bench/stream_bench.py --video /content/clips/webcam_person.mp4 --frames 81 --out $OUT/speed --sweep bench/sweeps/speed.json --save-video 0 --tag _eager > $OUT/speed_eager.log 2>&1
    python3 bench/stream_bench.py --video /content/clips/webcam_person.mp4 --frames 81 --out $OUT/speed --sweep bench/sweeps/speed.json --save-video 0 --tag _compiled --compile > $OUT/speed_compiled.log 2>&1
    log "speed done" ;;
  clips)
    log "clips start ($P_CLIP procs)"
    pids=(); for k in $(seq 0 $((P_CLIP - 1))); do python3 train/make_clips.py --out $DATA/clips --n $NCLIPS --frames $FRAMES --steps ${CLIP_STEPS:-16} --shard $k/$P_CLIP > $OUT/clips_$k.log 2>&1 & pids+=($!); done; wait "${pids[@]}"
    log "clips done: $(ls $DATA/clips/*.mp4 2>/dev/null | wc -l)" ;;
  grid)
    python3 train/make_teacher.py --clips $DATA/clips --out $OUT/grid --grid --sizes "${GRID_SIZE:-832x480}" --styles "${GRID_STYLES:-anime,pixar,comic,clay,watercolor,pencil,oil,cyberpunk}" --guidance ${GUIDANCE:-5} --strength ${STRENGTH:-0.75} > $OUT/grid.log 2>&1
    log "grid done" ;;
  teacher)
    log "teacher start ($P_TEACH procs, styles $STYLES)"
    pids=(); for k in $(seq 0 $((P_TEACH - 1))); do python3 train/make_teacher.py --clips $DATA/clips --out $TDIR --frames $TFRAMES --styles "$STYLES" --guidance ${GUIDANCE:-5} --strength ${STRENGTH:-0.75} --sizes "${SIZES:-448x256,832x480}" --styles-per-clip ${SPC:-2} --shard $k/$P_TEACH > $OUT/teacher_$k.log 2>&1 & pids+=($!); done; wait "${pids[@]}"
    log "teacher done: $(ls $TDIR/*.npz 2>/dev/null | wc -l) records" ;;
  distill)
    log "distill full start"
    python3 train/distill.py --data $TDIR --out $OUT/lora/$LNAME.safetensors --iters $ITERS --holdout "$HOLD" ${SIZES:+--sizes "$SIZES"} ${DISTILL_ARGS:-} > $OUT/distill_$LNAME.log 2>&1
    log "distill $LNAME done: $(tail -2 $OUT/distill_$LNAME.log | head -1 | cut -c1-80)" ;;
  pruned)
    log "distill pruned start"
    python3 train/distill.py --data $TDIR --out $OUT/lora/pruned16.safetensors --iters $ITERS --layers "$L16" --holdout "$HOLD" ${SIZES:+--sizes "$SIZES"} ${DISTILL_ARGS:-} > $OUT/distill_pruned.log 2>&1
    log "distill pruned done: $(tail -2 $OUT/distill_pruned.log | head -1 | cut -c1-80)" ;;
  eval)
    log "eval start"
    for clip in ${EVAL_CLIPS:-/content/clips/webcam_person.mp4 /content/data/clips/clip_000.mp4}; do
      n=$(basename $clip .mp4)
      python3 bench/stream_bench.py --video $clip --frames ${EVAL_FRAMES:-61} --out $OUT/eval_$n --sweep bench/sweeps/eval_base_${EVAL_RES:-256}.json --tag _base${EVAL_RES:-256} > $OUT/eval_${n}_base.log 2>&1
      for l in ${EVAL_LORAS:-full pruned16}; do
        [ -f $OUT/lora/$l.safetensors ] && python3 bench/stream_bench.py --video $clip --frames ${EVAL_FRAMES:-61} --out $OUT/eval_$n --sweep bench/sweeps/eval_student_${EVAL_RES:-256}.json --lora $OUT/lora/$l.safetensors --tag _$l${EVAL_RES:-256} > $OUT/eval_${n}_$l.log 2>&1
      done
    done
    log "eval done" ;;
  studentspeed)     # the student's speed at four sizes, eager and compiled, full and pruned
    log "studentspeed start"
    V=${SPEED_CLIP:-/content/clips/webcam_person.mp4}
    for l in ${EVAL_LORAS:-full pruned16}; do
      [ -f $OUT/lora/$l.safetensors ] || continue
      python3 bench/stream_bench.py --video $V --frames 61 --out $OUT/sspeed --sweep bench/sweeps/student_speed.json --lora $OUT/lora/$l.safetensors --tag _${l}_eager > $OUT/sspeed_${l}_eager.log 2>&1
      python3 bench/stream_bench.py --video $V --frames 61 --out $OUT/sspeed --sweep bench/sweeps/student_speed_compiled.json --lora $OUT/lora/$l.safetensors --tag _${l}_compiled --compile --save-video 0 > $OUT/sspeed_${l}_compiled.log 2>&1
    done
    log "studentspeed done" ;;
  pack)
    cd $OUT && tar czf /content/pack.tgz --exclude='*.safetensors' speed eval_* grid lora/*.json *.log status.log 2>/dev/null; ls -la /content/pack.tgz ;;
  *) echo "stage?"; exit 2 ;;
esac
