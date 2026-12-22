#!/bin/sh
# Runs the trainings on the GPU container (detached) with logs, one GPU each.
# usage: sh work/run_gpu_trains.sh [age|mood|gestures|nb|asd_av|asd_v|all]
set -e
cd /w
export CHATTY_DATA=/data_local/chatty-cv-test
export TORCH_THREADS=8
run() {
    gpu=$1
    name=$2
    shift 2
    CUDA_VISIBLE_DEVICES=$gpu nohup python -u "$@" > "work/logs/gpu_$name.log" 2>&1 &
    echo "started $name on GPU$gpu: $*"
}
case "${1:-all}" in
    age)      run 0 age work/train_age.py --epochs 25 --arch mobilenet_v3_small --size 112 --workers 6 ;;
    mood)     run 1 mood work/train_mood.py --epochs 30 --arch mobilenet_v3_small --size 112 --workers 6 ;;
    gestures) run 2 gestures work/train_gestures.py --epochs 30 --width 320 --height 240 ;;
    nb)       run 0 nb work/train_nb_crnn.py --steps 4000 --device cuda ;;
    asd_av)   run 0 asd_av work/train_asd.py --variant av --epochs 30 ;;
    asd_v)    run 1 asd_v work/train_asd.py --variant v --epochs 30 ;;
    all)
        run 0 age work/train_age.py --epochs 25 --arch mobilenet_v3_small --size 112 --workers 6
        run 1 mood work/train_mood.py --epochs 30 --arch mobilenet_v3_small --size 112 --workers 6
        run 2 gestures work/train_gestures.py --epochs 30 --width 320 --height 240 ;;
esac
