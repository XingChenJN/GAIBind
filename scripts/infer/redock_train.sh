TRAIN_FOLDER=/root/autodl-tmp
DOCK_FOLDER=/root/autodl-tmp/dock_results/energy_train
PYTHONPATH=gaibind/ python inference.py -test_csv $TRAIN_FOLDER/train/general_PL_2020.csv \
-work_path $TRAIN_FOLDER/poses \
-ensemble /root/GAIBind/lightning_logs/general_PL_2020_GAIBind_Energy/version_5/ \
-ligand_folder ligand/rcsb \
-gpus 1 \
-batch_size 1 \
-posfix *val_loss* \
-energy_output_folder $DOCK_FOLDER \
-reload


WORK_PATH=/root/autodl-tmp/train
DOCK_OUTPUT_DIR=/root/autodl-tmp/dock_results/energy_train 
mkdir -p $DOCK_OUTPUT_DIR

OMP_NUM_THREADS="64,64" python docking/reconstruct_ligands.py -y --cwd $DOCK_OUTPUT_DIR --find_all find  
python docking/reconstruct_ligands.py -y --cwd $DOCK_OUTPUT_DIR --find_all stat

python docking/merge_summary_input.py $DOCK_OUTPUT_DIR/ligand_reconstructing/stat_concated.csv $WORK_PATH/general_PL_2020.csv  # gather information of rmsd, enery, num_torsions and poserank(cid, id of the conformation in a sdf)
mv $DOCK_OUTPUT_DIR/ligand_reconstructing $WORK_PATH/infer
