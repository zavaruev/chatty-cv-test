#!/bin/sh
# Runs the solution on each test split and prints the official metrics.
# usage: sh work/make_answers.sh [age|mood|gestures|asd|all]
set -e
cd /w
export CHATTY_DATA=/data_local/chatty-cv-test
D=$CHATTY_DATA
T=/w/data/chatty-cv-test-v1/chatty-cv-test
mkdir -p work/answers
do_age() {
    python solution/run age $D/data/age/test/input work/answers/age.csv
    python $T/tools/metrics.py age $D/data/age/test/labels.csv work/answers/age.csv
}
do_mood() {
    python solution/run mood $D/data/mood/test/input work/answers/mood.csv
    python $T/tools/metrics.py mood $D/data/mood/test/labels.csv work/answers/mood.csv
}
do_gestures() {
    python solution/run gestures $D/data/gestures/test/input work/answers/gestures.csv
    python $T/tools/metrics.py gestures $D/data/gestures/test/labels.csv work/answers/gestures.csv
}
do_teach() {
    python solution/run teach $D/data/teach/test/input work/answers/teach.csv
    python $T/tools/metrics.py teach $D/data/teach/test/labels.csv work/answers/teach.csv
}
do_notebook() {
    python solution/run notebook $D/data/notebook/test/input work/answers/notebook.csv
    python $T/tools/metrics.py notebook $D/data/notebook/test/labels.csv work/answers/notebook.csv
}
do_pose() {
    python solution/run pose $D/data/pose/test/input work/answers/pose.json
    python $T/tools/metrics.py pose $D/data/pose/test/keypoints.json work/answers/pose.json
}
do_lips() {
    python solution/run lips $D/data/lips/test/input work/answers/lips.csv
    python $T/tools/metrics.py lips $D/data/lips/test/labels.csv work/answers/lips.csv
}
do_asd() {
    python solution/run asd $D/data/asd/test/input work/answers/asd_av.csv --variant av
    python $T/tools/metrics.py asd $D/data/asd/test/faces.csv work/answers/asd_av.csv
    python solution/run asd $D/data/asd/test/input work/answers/asd_v.csv --variant v
    python $T/tools/metrics.py asd $D/data/asd/test/faces.csv work/answers/asd_v.csv --video-only
}
case "${1:-all}" in
    age) do_age ;; mood) do_mood ;; gestures) do_gestures ;; teach) do_teach ;;
    notebook) do_notebook ;; asd) do_asd ;; pose) do_pose ;; lips) do_lips ;;
    all) do_age; do_mood; do_gestures; do_notebook; do_teach; do_pose; do_lips; do_asd ;;
esac
