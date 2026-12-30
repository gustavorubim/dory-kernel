#!/bin/bash
# publish.sh : copies the climb from the folder where it runs into the repository, without texts and trained weights
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"; A=build/train/arena; W=windows/drafter
[ -d $A ] || { echo "nothing to copy"; exit 1; }
cp $A/{README.md,pipeline.py,climb.py,report.py,export.py,prepare.py,coverage.py,clean.py,check_score.py,start.sh,publish.sh,queue.json,ledger.jsonl,champion.json,noise.json,again.json,engine_test.json,climb.html,phone.py,check.sh,rounds_of_diffusion.py,long_blocks.py,seven.py,seven_plot.py,seven_curves.py,study_plot.py,milestones.py,drafter_plot.py,report_plot.py,seven_score.txt} $W/
cp $A/src/train.cu $W/src/; cp build/real/make_real.py build/real/collect.sh build/more_prompts.py $W/data/; cp build/{make_deep.py,versus.py,on_judge.py,prof_guess.py,same.py,long_context.py,long_plot.py} $W/engine/
mkdir -p $W/plots; cp $A/phone/*.png $W/plots/
for f in $A/runs/*.result.json; do n=$(basename $f .result.json); cp $f $A/runs/$n.jsonl $W/runs/; done
