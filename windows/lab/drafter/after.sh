#!/bin/bash
# after.sh : when "again" is done: its value, the average with its start, and engines with it.
cd $(cd "$(git rev-parse --git-common-dir)/.." && pwd)/build/attention/arena; PY="uv run --offline --with numpy python -u"
until [ -f runs/again.finished ]; do sleep 1; done; sleep 4; echo "again done $(date +%H:%M)"
( cd ../../climb-058; python quiet.py bash -c "cd ../attention/arena; $PY soup.py soup_new more_text again" ) || echo "soup failed"
$PY verdict.py more_text again soup_new || echo "verdict failed"
for n in again soup_new; do $PY export7.py $n $n.bin | tail -n 2; done
echo "after done $(date +%H:%M)"
