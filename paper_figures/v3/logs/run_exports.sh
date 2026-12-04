cd /home/analysis/mossbauer_analysis/paper_figures/v3
source /tmp/claude-1002/-home-analysis-mossbauer-analysis/1b4569d5-9929-40ee-8990-c7365cdb4985/scratchpad/v3env.sh
for e in "$@"; do echo "$(date +%T) start $e"; /home/analysis/anaconda3/bin/python -u scripts/$e.py > logs/$e.log 2>&1 && echo "$(date +%T) done $e" || echo "$(date +%T) FAILED $e"; done
