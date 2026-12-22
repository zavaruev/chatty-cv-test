#!/bin/sh
set -e
cd /w
# safety bundle of the whole current history
git bundle create /tmp/chatty-repo-backup.bundle --all >/dev/null 2>&1 || true
ls -la /tmp/chatty-repo-backup.bundle 2>/dev/null || true

pip install -q git-filter-repo 2>&1 | tail -1 || true

git filter-repo --force --invert-paths \
  --path work/logs \
  --path work/minidata2 \
  --path work/answers \
  --path work/bin \
  --path work/models \
  --path work/nb_lines \
  --path work/nb_dbg \
  --path work/nb_synth \
  --path-glob 'work/*.onnx' \
  --path-glob 'work/*.npz' \
  --path-glob 'work/*.json' \
  --path-glob 'work/*.txt'

git remote add origin https://github.com/zavaruev/chatty-cv-test.git 2>/dev/null || true
git config credential.helper '!f() { echo username=x-access-token; echo password=$(cat /root/.git-pat); }; f'
echo "--- after rewrite:"
git log --oneline | head -5
git count-objects -vH | tail -3
