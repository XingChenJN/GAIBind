######
# Energy
# PYTHONPATH=gaibind python gaibind/pre.py -data_path /root/autodl-tmp/train/general_PL_2020.csv \
# -work_path /root/autodl-tmp/poses \
# -filter_type normal \
# -dataset sbdd \
# -ligand_folder ligand/rcsb \
# -reload
######
# Affinity
# export TMPDIR=~/tmp
# export TEMP=~/tmp
# export TMP=~/tmp
# PYTHONPATH=gaibind python gaibind/pre.py -data_path /root/autodl-tmp/train/general_PL_2020_round0_full.csv \
# -work_path /root/autodl-tmp/poses \
# -filter_type full \
# -dataset sbdd \
# -reload \
# -affinity_pre
###
# Affinity-Normal
export TMPDIR=/root/autodl-tmp/tmp
mkdir -p $TMPDIR
PYTHONPATH=gaibind python gaibind/pre.py -data_path ./data/train/general_PL_2020.csv \
-work_path ./data/poses \
-ligand ligand/rcsb \
-filter_type normal \
-dataset sbdd \
-reload \
-affinity_pre
