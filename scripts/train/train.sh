###
# Energy
# PYTHONPATH=gaibind/ CUDA_VISIBLE_DEVICES=0,1,2 python train.py -data_path /root/autodl-tmp/train/general_PL_2020.csv \
# -work_path /root/autodl-tmp/poses \
# -ligand ligand/rcsb \
# -seed 1111 \
# -filter_type normal \
# -native_sampler 0 \
# -Code Energy \
# -batch_size 1 \
# -gpus 3 \
# -method Gnina2 \
# -patience 30 \
# -early_stop_metric val_loss \
# -early_stop_mode min \
# -affinity_pre \
# --warmup_updates 11000 \
# --peak_lr 0.0005 \
# --n_layers 6 \
# --hidden_dim 128 \
# --num_heads 8 \
# --dropout_rate 0.1 \
# --attention_dropout_rate 0.1 \
# --weight_decay 1e-5 \
# --energy_mode True \
# --resume_ckpt "/root/GAIBind/lightning_logs/general_PL_2020_GAIBind_Energy/version_5/checkpoints/last.ckpt" --logger_version 5

#####
# Affinity&PoseScore
# PYTHONPATH=gaibind/ CUDA_VISIBLE_DEVICES=0 python train.py -data_path /root/autodl-tmp/train/general_PL_2020_round0_full.csv \
# -work_path /root/autodl-tmp/poses \
# -seed 1111 \
# -filter_type full \
# -native_sampler 0 \
# -Code affinity \
# -batch_size 1 \
# -gpus 1 \
# -method Gnina2 \
# -patience 30 \
# -early_stop_metric val_loss \
# -early_stop_mode min \
# -affinity_pre \
# --warmup_updates 10000 \
# --peak_lr 0.0008 \
# --n_layers 6 \
# --hidden_dim 128 \
# --num_heads 8 \
# --dropout_rate 0.1 \
# --attention_dropout_rate 0.1 \
# --weight_decay 1e-5 \
# --pose_sel_mode True
# #####
# # Affinity Normal
PYTHONPATH=gaibind/ CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python train.py -data_path /root/autodl-tmp/train/general_PL_2020.csv \
-work_path /root/autodl-tmp/poses \
-ligand ligand/rcsb \
-seed 1111 \
-filter_type normal \
-native_sampler 1 \
-Code affinity_normal \
-batch_size 1 \
-gpus 6 \
-method Gnina2 \
-patience 30 \
-early_stop_metric val_loss \
-early_stop_mode min \
-affinity_pre \
--warmup_updates 10000 \
--peak_lr 0.0004 \
--n_layers 6 \
--hidden_dim 128 \
--num_heads 8 \
--dropout_rate 0.1 \
--attention_dropout_rate 0.1 \
--weight_decay 1e-5