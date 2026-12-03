WORK_PATH=/root/autodl-tmp/benchmarks/affinity


# below is kinase affinity prediction, it may take a little bit long time to predict.
PYTHONPATH=gaibind/ python inference.py -test_csv ${WORK_PATH}/input_csv/kinase_test.csv \
-work_path ${WORK_PATH} \
-ligand_folder infer/ \
-ensemble /root/GAIBind/lightning_logs/general_PL_2020_GAIBind_affinity_normal/model0 \
-use_ff_ligands "" \
-use_mid \
-gpus 1 \
-batch_size 10 \
-posfix "*val_loss*"