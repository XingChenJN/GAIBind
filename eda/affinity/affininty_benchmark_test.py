import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from math import sqrt

def rmse(col1, col2):
    return sqrt(mean_squared_error(col1, col2))

root = '/root/GAIBind/result'  # normal_affinity, pGNN
####
method = 'spearman'  # pearson, spearman 
predict_method = 'pred_pIC50'
print(f"method:{method}, predicted_method:{predict_method}")
###
# LSD1
###
df = pd.read_csv(f'{root}/lsd1_project_ensemble.csv')  # n=55
score = df.corr(method, numeric_only=True)['pIC50'][predict_method]
print(f"n={len(df)}, LSD1:", score)
####
# Mpro169
####
df = pd.read_csv(f'{root}/mPro_covalent_test_ensemble.csv') # n=142
inter_score = []
for i in range(1, 5):
    tmp_df = df[df['Molecule ID'].str.contains(f'{i}type')]
    table = tmp_df.corr(method, numeric_only=True)['pIC50']
    score = table[predict_method]
    #
    inter_score.append(score)
print(f"n={len(df)}, MPro169-test:", np.mean(inter_score))
###
# Mpro-project
###
df = pd.read_csv(f'{root}/mPro_project_ensemble.csv')  # n=22
score = df.corr(method, numeric_only=True)['pIC50'][predict_method]  # glide-Sp, -0.479
print(f"n={len(df)}, MPro169-project:", score)
# ######
# # kinase
# ######
print('=' * 100)
df = pd.read_csv(f'{root}/kinase_test_ensemble.csv') # n=3443, target=45  # kinase_test_ensemble.loss.csv
print(df.corr(numeric_only=True)['pIC50'])
# GAIBind
# Filter
filter_data = []
for t in df['Target'].unique():
    tmp = df[df['Target'] == t]
    filter_data.append([t, tmp['Molecule ID'].unique().tolist()])

methods = ['pred_pIC50', 'gnina', 'vina', 'pGNN', 'normal_interformer']
for predict_method in methods:
    n = 0
    messages = []
    for t, mids in filter_data:
        tmp_df = df[(df['Target'] == t) & (df['Molecule ID'].isin(mids))]
        if predict_method == 'pred_pIC50':
            if 'pred_pose' in tmp_df:
                tmp_df = tmp_df.sort_values('pred_pose', ascending=False)
            pass
        elif predict_method == 'vina':
            tmp_df = tmp_df.sort_values('vina', ascending=True)
        #
        tmp_df = tmp_df.groupby(['Target', 'Molecule ID']).head(1)
        if len(tmp_df) > 30:
            r = tmp_df.corr(method, numeric_only=True)['pIC50'][predict_method]
            n += len(tmp_df)
            messages.append([t, predict_method, r, len(tmp_df)])
    messages.sort(key=lambda x: x[2], reverse=True)
    print(messages)
    all_r = [x[2] for x in messages]
    print(f"[{predict_method}] Kinase, n={n}, target:{len(all_r)}, avg_per_R:", np.mean(all_r))
    print('=' * 100)
####
# tmp_df
# Stats
# df.hist()
# df[df['Target'] == '3d0e']