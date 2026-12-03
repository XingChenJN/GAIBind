import os
import pickle
from rdkit import Chem

import torch
import torch.nn as nn
import math
import shelve
from model.sbdd_model import SBDD
from model.transformer.graphormer.graphformer_utils import init_embedding, ComplexEncoder, EncoderLayer, \
    PositionwiseFeedForward

from .layers.transfomer_encoder import TransformerEncoder
from .layers.triangle_attn import PairUpdate, Pair2mol
from .layers.utils import NonLinearHead, DistanceHead, GaussianLayer
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence



class AtomHead(nn.Module):
    def __init__(self, hidden_dim, node_feat_size, dropout_rate=0.2):
        super(AtomHead, self).__init__()
        self.node_ln = nn.LayerNorm(hidden_dim)
        self.atom_type_proj = PositionwiseFeedForward(hidden_dim, hidden_dim * 4, d_out=node_feat_size,
                                                      dropout=dropout_rate)
        self.loss_fn = nn.CrossEntropyLoss(reduction='mean', ignore_index=0)
        self.init_param()

    def init_param(self):
        self.apply(lambda module: init_embedding(module))

    def forward(self, node_feats, node_x):
        node_x = node_x.squeeze(-1).long()
        node_feats = node_feats[:, 1:, :]  # exclude vn node
        atom_type_hat = self.atom_type_proj(node_feats)
        atom_type_hat = atom_type_hat.transpose(1, 2)
        ce_loss = 0.001 * self.loss_fn(atom_type_hat, node_x)
        return ce_loss


class VinaScoreHead(nn.Module):
    def __init__(self, hidden_dim, node_featurizer, dropout=0.2, energy_output_folder='', edge_output_layer=True):
        super(VinaScoreHead, self).__init__()
        self.num_atom_types = 29
        self.train_dist_cut_off = 4.0  # cut_off + 1.9 * 2 = real_distance, approximately 8.0 A
        self.node_featurizer = node_featurizer
        # trainable parameters
        self.pair_ln = nn.LayerNorm(hidden_dim)
        self.node_ln = nn.LayerNorm(hidden_dim)
        self.final_pair_ln = nn.LayerNorm(hidden_dim)
        # Gaussian Heads
        self.meanHead = PositionwiseFeedForward(hidden_dim, hidden_dim * 2, d_out=4, dropout=dropout)
        self.sigmaHead = PositionwiseFeedForward(hidden_dim, hidden_dim * 2, d_out=4, dropout=dropout)
        self.WeightHead = PositionwiseFeedForward(hidden_dim, hidden_dim * 2, d_out=4, dropout=dropout)
        # init
        self.init_param()
        # Vina Section
        self.vdw_table = self.make_vdw_table(node_featurizer)
        self.make_hydro_hbond_table()
        # Output Energy
        self.energy_output_folder = energy_output_folder
        print(f"# [GAIBind] energy_output_fodler:{energy_output_folder}")
        # Ablation Study
        self.use_edge_output_layer = edge_output_layer

    def init_param(self):
        self.apply(lambda module: init_embedding(module))

    def make_vdw_table(self, node_featurizer):
        edge_space = 29 ** 2
        table = torch.zeros([edge_space, 1])
        for i in range(28):
            for j in range(28):
                vdw_1 = node_featurizer.atom_type_data[i].xs_radius
                vdw_2 = node_featurizer.atom_type_data[j].xs_radius
                index = (1 + i) * 29 + (1 + j)
                table[index] = vdw_1 + vdw_2
        vdw_embedding = nn.Embedding(edge_space, 1).requires_grad_(False)
        vdw_embedding.weight = torch.nn.Parameter(table)
        vdw_embedding.weight.requires_grad = False
        return vdw_embedding

    def make_hydro_hbond_table(self):
        edge_space = 29 ** 2
        hydro_list = [3, 5, 18, 19, 20, 21]  # CH, ACH, F, CL, B, I
        acceptor_list = [9, 10, 13, 14]  # NDA, NA, ODA, OA
        donnor_list = [8, 9, 12, 13]  # XD, XDA, OD, ODA
        #
        hydro_table = torch.zeros([edge_space, 1])
        hbond_table = torch.zeros([edge_space, 1])
        for h_id in hydro_list:
            for h2_id in hydro_list:
                index = h_id * 29 + h2_id
                hydro_table[index] = 1.
        for a_id in acceptor_list:
            for d_id in donnor_list:
                index = a_id * 29 + d_id
                hbond_table[index] = 1.
                index = d_id * 29 + a_id
                hbond_table[index] = 1.
        # assign to embedding
        hydro_embedding = nn.Embedding(edge_space, 1).requires_grad_(False)
        hydro_embedding.weight = torch.nn.Parameter(hydro_table)
        hydro_embedding.weight.requires_grad = False
        self.hydro_table = hydro_embedding
        hbond_embedding = nn.Embedding(edge_space, 1).requires_grad_(False)
        hbond_embedding.weight = torch.nn.Parameter(hbond_table)
        hbond_embedding.weight.requires_grad = False
        self.hbond_table = hbond_embedding

    def atom_type2pair_type(self, x: torch.Tensor) -> torch.Tensor:
        # [b, n, 1]
        atoms_type_x = torch.where(x >= self.num_atom_types, x - self.num_atom_types,
                                   x)  # 29-th is the 0-idx in pocket-atoms-type
        pair_type = atoms_type_x[:, :, None, :] * self.num_atom_types + atoms_type_x[:, None, :]
        return pair_type

    def edge_output_layer(self, node_feats, pair_feats):
        pair_feats = pair_feats[:, 1:, 1:, :]  # [b, n, n, h]
        pair_feats = self.pair_ln(pair_feats)
        pair_feats = (pair_feats + pair_feats.transpose(1, 2)) * 0.5  # merge from L->P, and P->L
        # 2. node_feats=[b, n, d]
        node_feats = self.node_ln(node_feats[:, 1:])  # exclude vn node
        node_feats = torch.einsum('b i d, b j d-> b i j d', node_feats, node_feats)
        #####
        # Predict the closest pair
        final_pair_feats = node_feats + pair_feats
        final_pair_feats = self.final_pair_ln(final_pair_feats)
        return final_pair_feats

    def gaussian(self, d, mean, width):
        # 确保width有合理的最小值，避免除零或数值不稳定
        width = width.clamp(min=1e-4)
        # 确保d和mean在合理范围内
        d = safe_tensor(d)
        mean = safe_tensor(mean)
        normal = torch.distributions.Normal(mean, width)
        # 使用expand_as前确保形状匹配
        d_expanded = d.expand_as(normal.loc)
        logik = normal.log_prob(d_expanded)
        # 最后处理可能的NaN或Inf
        logik = safe_tensor(logik)
        return logik

    def mdn_loss(self, logPro, pi_soft, close_pairs_mask, y):
        close_pairs_mask = close_pairs_mask.squeeze(-1)  # [b, n, n]
        y_mask = (y >= 0.).view(-1)  # [b, 1, 1]
        b, n, _ = close_pairs_mask.shape
        ####
        # Cross-Entropy
        y_mask = y_mask.long().view(b, 1, 1)
        # default
        # 安全处理pi_soft，确保没有太小的值导致log后出现极端负值
        pi_soft = pi_soft.clamp(min=1e-6)
        mix_loglik = torch.log(pi_soft) + logPro
        # 检测mix_loglik中的NaN值
        mix_loglik = detect_nan(mix_loglik, "VinaScoreHead_mix_loglik")
        
        # 处理可能的极端值
        mix_loglik = safe_tensor(mix_loglik)
        loglik = torch.logsumexp(mix_loglik, dim=-1)
        loglik = loglik * close_pairs_mask
        # neg_lik, it is hard to handle
        # 安全处理exp(logPro)防止溢出
        exp_logPro = torch.exp(logPro.clamp(max=20))  # 限制最大值防止exp爆炸
        neg_lik = (pi_soft * exp_logPro).sum(dim=-1)
        # 确保1-neg_lik在合理范围内，避免log(接近0)
        neg_lik = torch.log((1. - neg_lik).clamp(min=1e-6))
        # 检测neg_lik中的NaN值
        neg_lik = detect_nan(neg_lik, "VinaScoreHead_neg_lik")
        
        neg_lik = neg_lik * close_pairs_mask
        # ce-loss
        ce_loss = -(y_mask * loglik + (1 - y_mask) * neg_lik)
        ce_mean_loss = ce_loss.mean()
        ### Log
        ce_pos_loss = -(y_mask * loglik).mean()
        return ce_mean_loss, ce_pos_loss

        
    def GaussianScore(self, d, vdw_pair, pair_type, pair_mask, ligand_mask, pair_emb, batched_data):
        #
        from gaibind.model.transformer.graphormer.utils_nan import log_debug
        log_debug(f"GaussianScore计算 - 样本ID: {batched_data['pdb'][0]}")
        # 检查输入参数
        D_orig = batched_data['D']
        D_orig = detect_nan(D_orig, "GaussianScore_D_orig")
        vdw_pair = detect_nan(vdw_pair, "GaussianScore_vdw_pair")
        d = detect_nan(d, "GaussianScore_d_before_safe")
        
        # 检查D和d的范围
        if not torch.isnan(D_orig).any() and not torch.isnan(d).any():
            log_debug(f"D统计: min={D_orig.min().item():.4f}, max={D_orig.max().item():.4f}, mean={D_orig.mean().item():.4f}")
            log_debug(f"d统计: min={d.min().item():.4f}, max={d.max().item():.4f}, mean={d.mean().item():.4f}")
        
        d = safe_tensor(d)
        d = detect_nan(d, "GaussianScore_d_after_safe")
        
        pair_emb = safe_tensor(pair_emb)
        pair_emb = detect_nan(pair_emb, "GaussianScore_pair_emb")
        
        close_pairs_mask = (d < self.train_dist_cut_off) & pair_mask
        hydro_pair = self.hydro_table(pair_type).bool()  # & (d < 1.5)
        hbond_pair = self.hbond_table(pair_type).bool()  # & (d < 0.)
        # vdw-terms
        mean = F.elu(self.meanHead(pair_emb))  # + 1.
        # sigma = F.elu(self.sigmaHead(pair_emb)) + 1. + 1e-5
        sigma = F.elu(self.sigmaHead(pair_emb)) + 1.1
        sigma = sigma.clamp(min=1e-2)

        all_terms = self.gaussian(d, mean, sigma)  # * vdw_pair_mask
        vdw_term0 = all_terms[:, :, :, 0, None]
        vdw_term1 = all_terms[:, :, :, 1, None]
        # hydro-terms
        hydro_term = all_terms[:, :, :, 2, None]
        hydro_term = hydro_term * hydro_pair
        # hbond-terms
        hbond_term = all_terms[:, :, :, 3, None]
        hbond_term = hbond_term * hbond_pair
        ####
        pi = self.WeightHead(pair_emb)
        pi = detect_nan(pi, "VinaScoreHead_pi")
        
        # mask by hydro_pair and hbond_pair
        hydro_soft_mask = torch.where(hydro_pair, torch.tensor(0.).to(d), torch.tensor(float('-inf')).to(d))
        hbond_soft_mask = torch.where(hbond_pair, torch.tensor(0.).to(d), torch.tensor(float('-inf')).to(d))
        zero_soft_mask = torch.zeros_like(hydro_soft_mask)
        
        # 检查mask
        mask_parts = [zero_soft_mask, zero_soft_mask, hydro_soft_mask, hbond_soft_mask]
        for i, mask_part in enumerate(mask_parts):
            mask_part = detect_nan(mask_part, f"VinaScoreHead_mask_part{i}")
        
        mask = torch.cat([zero_soft_mask, zero_soft_mask, hydro_soft_mask, hbond_soft_mask], dim=-1)
        mask = detect_nan(mask, "VinaScoreHead_mask")
        
        pi_masked = pi + mask
        pi_masked = detect_nan(pi_masked, "VinaScoreHead_pi_masked")
        
        pi_soft = torch.softmax(pi_masked, dim=-1) + 1e-9
        pi_soft = detect_nan(pi_soft, "VinaScoreHead_pi_soft")
        
        loglik = torch.cat([vdw_term0, vdw_term1, hydro_term, hbond_term], dim=-1)
        loglik = detect_nan(loglik, "VinaScoreHead_loglik")
        
        # Loss
        mean_mdn_loss, mdn_pos_loss = self.mdn_loss(loglik, pi_soft, close_pairs_mask, batched_data['y'])
        ##
        if self.energy_output_folder:
            target = batched_data['pdb'][0]
            output_f = f'{self.energy_output_folder}/gaussian_predict/{target}_G.db'
            with shelve.open(output_f) as db:
                last_id = len(db) if len(db) else 0
                print(f"[GAIBind] Gussian Score ->{target}-{last_id}")
                data = {'ligand_len': batched_data['ligand_len'].cpu().numpy(),
                        'pocket_len': batched_data['pocket_len'].cpu().numpy(),
                        'pi': pi_soft.cpu().float().numpy().squeeze(0),
                        'mean': mean.cpu().float().numpy().squeeze(0),
                        'sigma': sigma.cpu().float().numpy().squeeze(0),
                        'hbond_pair': hbond_pair.cpu().numpy().squeeze(0),
                        'hydro_pair': hydro_pair.cpu().numpy().squeeze(0),
                        'd': d.cpu().numpy().squeeze(0),
                        'vdw_pair': vdw_pair.cpu().numpy().squeeze(0),
                        }
                db[str(last_id)] = data

        return mean_mdn_loss, mdn_pos_loss

    def forward(self, node_feats, pair_feats, batched_data):
        D, x, pair_mask, ligand_mask = batched_data['D'], batched_data['x'], batched_data['pair_mask'], batched_data[
            'ligand_mask']
        # Edge output Layer
        if self.use_edge_output_layer:
            pair_emb = self.edge_output_layer(node_feats, pair_feats)
        else:
            pair_emb = pair_feats[:, 1:, 1:, :]
        # Pair-Type
        pair_type = self.atom_type2pair_type(x).squeeze(-1)
        vdw_pair = self.vdw_table(pair_type)  # [b, n, n, 1], (d < 5.)
        d = D - vdw_pair
        # EnergyScore
        gScore_loss, gScore_pos_loss = self.GaussianScore(d, vdw_pair, pair_type, pair_mask, ligand_mask, pair_emb,
                                                          batched_data)
        return 0., gScore_loss, gScore_pos_loss
###debug_tensornan3.20
def debug_tensor(tensor, name="tensor"):
    if torch.isnan(tensor).any():
        print(f"{name} contains NaN!")
    if torch.isinf(tensor).any():
        print(f"{name} contains Inf!")
    print(f"{name} stats: min={tensor.min().item()}, max={tensor.max().item()}, mean={tensor.mean().item()}, std={tensor.std().item()}")

# 导入NaN检测函数
from gaibind.model.transformer.graphormer.utils_nan import detect_nan, print_nan_detection_summary

def safe_get(args, key, default_val):
    return args[key] if key in args else default_val


def pad_pair_sequence(pair_list):
    """对列表中每个形状为 [L, L, D] 的张量 pad 到 batch 内最大 L，并返回 [B, max_L, max_L, D]"""
    max_len = max([p.shape[0] for p in pair_list])
    padded = []
    for p in pair_list:
        L, _, D = p.shape
        if L < max_len:
            pad_size = max_len - L
            # 第一个维度 padding
            pad_tensor1 = torch.zeros((pad_size, L, D), device=p.device, dtype=p.dtype)
            p_padded = torch.cat([p, pad_tensor1], dim=0)
            # 第二个维度 padding
            pad_tensor2 = torch.zeros((max_len, pad_size, D), device=p.device, dtype=p.dtype)
            p_padded = torch.cat([p_padded, pad_tensor2], dim=1)
        else:
            p_padded = p
        padded.append(p_padded)
    return torch.stack(padded, dim=0)

def safe_tensor(t: torch.Tensor, fill_val=0.0, clamp_val=1e4):
    """
    将张量t中的 NaN/Inf 替换掉并进行数值钳制。
    fill_val：NaN 的替换值
    clamp_val：正无穷 Inf 的替换值（并同时对张量做 [-clamp_val, clamp_val] 的数值钳制）
    """
    t = torch.nan_to_num(t, nan=fill_val, posinf=clamp_val, neginf=-clamp_val)
    t = torch.clamp(t, -clamp_val, clamp_val)
    
    return t

def split_gaibind_output_fixed(node_out, edge_out, fixed_pocket_num, fixed_ligand_num, batched_data):
    """
    假设 node_out 的形状为 [B, N_total, D]，其中 N_total 固定为 fixed_pocket_num + fixed_ligand_num，
    即蛋白 pad 到固定数（例如230），配体 pad 到固定数（例如40）。
    同样 edge_out 的形状为 [B, N_total, N_total, D].

    返回：
      pocket_encoder_rep: [B, fixed_pocket_num, D]
      ligand_encoder_rep: [B, fixed_ligand_num, D]
      pocket_encoder_pair_rep: [B, fixed_pocket_num, fixed_pocket_num, D]
      ligand_encoder_pair_rep: [B, fixed_ligand_num, fixed_ligand_num, D]
      z_mask: [B, fixed_pocket_num, fixed_ligand_num] —— 蛋白与配体之间的 mask (1有效, 0 padding)
      pocket_mask_2d: [B, fixed_pocket_num, fixed_pocket_num]
      ligand_mask_2d: [B, fixed_ligand_num, fixed_ligand_num]
    """
    # 直接根据固定尺寸进行切分
    pocket_encoder_rep = node_out[:, :fixed_pocket_num, :]          # [B, fixed_pocket_num, D]
    ligand_encoder_rep = node_out[:, fixed_pocket_num:fixed_pocket_num+fixed_ligand_num, :]  # [B, fixed_ligand_num, D]

    pocket_encoder_pair_rep = edge_out[:, :fixed_pocket_num, :fixed_pocket_num, :]
    ligand_encoder_pair_rep = edge_out[:, fixed_pocket_num:fixed_pocket_num+fixed_ligand_num,
                                       fixed_pocket_num:fixed_pocket_num+fixed_ligand_num, :]

    # 根据 batched_data['pocket_len'] 与 batched_data['ligand_len']（真实长度）构造 mask
    device = node_out.device
    B = node_out.size(0)
    pocket_indices = torch.arange(fixed_pocket_num, device=device).unsqueeze(0)  # [1, fixed_pocket_num]
    ligand_indices = torch.arange(fixed_ligand_num, device=device).unsqueeze(0)  # [1, fixed_ligand_num]
    # 这里使用真实长度来构造 mask
    pocket_len = batched_data['pocket_len'].unsqueeze(1)  # [B, 1]
    ligand_len = batched_data['ligand_len'].unsqueeze(1)    # [B, 1]
    pocket_mask = (pocket_indices < pocket_len).float()      # [B, fixed_pocket_num]
    ligand_mask = (ligand_indices < ligand_len).float()        # [B, fixed_ligand_num]
    z_mask = pocket_mask.unsqueeze(2) * ligand_mask.unsqueeze(1)       # [B, fixed_pocket_num, fixed_ligand_num]
    pocket_mask_2d = pocket_mask.unsqueeze(2) * pocket_mask.unsqueeze(1) # [B, fixed_pocket_num, fixed_pocket_num]
    ligand_mask_2d = ligand_mask.unsqueeze(2) * ligand_mask.unsqueeze(1) # [B, fixed_ligand_num, fixed_ligand_num]
    return (pocket_encoder_rep, ligand_encoder_rep,
            pocket_encoder_pair_rep, ligand_encoder_pair_rep,
            z_mask, pocket_mask_2d, ligand_mask_2d)



class GAIBind(SBDD):
    def __init__(
        self,
        args
    ):
        super().__init__(args)
        hidden_dim = args['hidden_dim']
        num_heads = args['num_heads']
        attention_dropout_rate = args['attention_dropout_rate']
        dropout_rate = args['dropout_rate']
        intput_dropout_rate = args['intput_dropout_rate']
        ffn_dim = hidden_dim * args['ffn_scale']
        n_layers = args['n_layers']
        node_feat = args['node_feat_size']
        edge_feat = 0 if args[
            'energy_mode'] else args['edge_feat_size']  # disable edge feature while on predicting energy
        angle_feat_size = args['angle_feat_size']
        # RBF
        K = args['rbf_K']
        rbf_cutoff = args['rbf_cutoff']
        self.num_heads = num_heads


        # Embedding
        self.complex_feat_layer = ComplexEncoder(node_feat, edge_feat, hidden_dim, num_heads, intput_dropout_rate,
                                                 angle_feat_size, K, rbf_cutoff)
        # Transformer-Encoder
        self.intra_encoder = nn.ModuleList(
            [EncoderLayer(hidden_dim, ffn_dim, dropout_rate, attention_dropout_rate, num_heads, i)
             for i in range(n_layers)])
        self.inter_encoder = nn.ModuleList(
            [EncoderLayer(hidden_dim, ffn_dim, dropout_rate, attention_dropout_rate, num_heads, i)
             for i in range(n_layers // 2)])

        encoder_layers = safe_get(args, 'encoder_layers', 5)
        node_emb_dropout = safe_get(args, 'node_emb_dropout', 0.2)
        node_embed_dim = safe_get(args, 'node_embed_dim', 128)
        node_ffn_dim = safe_get(args, 'node_ffn_dim', 128)
        node_attn_heads = safe_get(args, 'node_attn_heads', 64)
        node_ffn_dropout = safe_get(args, 'node_ffn_dropout', 0.2)
        node_attn_dropout = safe_get(args, 'node_attn_dropout', 0.1)
        edge_embed_dim = safe_get(args, 'edge_embed_dim', 128)
        edge_attn_heads = safe_get(args, 'edge_attn_heads', 4)
        edge_attn_size = safe_get(args, 'edge_attn_size', 32)
        edge_dropout = safe_get(args, 'edge_dropout', 0.2)



        pair_hidden_dim = safe_get(args, 'pair_hidden_dim', 64)
        pair_attn_size = safe_get(args, 'pair_attn_size', 32)
        pair_attn_heads = safe_get(args, 'pair_attn_heads', 4)
        pair_drop_ratio = safe_get(args, 'pair_drop_ratio', 0.2)  # 注意这里是 float
        pair_blocks = safe_get(args, 'pair_blocks', 4)

        # encoder -Moltransformer
        self.encoder = TransformerEncoder(
            encoder_layers,
            node_emb_dropout,
            node_embed_dim,
            node_ffn_dim,
            node_attn_heads,
            node_ffn_dropout,
            node_attn_dropout,
            edge_embed_dim,
            edge_attn_heads,
            edge_attn_size,
            edge_dropout
        )

        self.inter_blocks = pair_blocks
        self.mlp_z = NonLinearHead(node_embed_dim, edge_embed_dim)

        self.inter_model = nn.ModuleList([
            PairUpdate(edge_embed_dim,
                       pair_hidden_dim,
                       pair_attn_size,
                       pair_attn_heads,
                       pair_drop_ratio)
            for _ in range(self.inter_blocks)
        ])

        self.pair2mol = nn.ModuleList([
            Pair2mol(edge_embed_dim,
                     pair_hidden_dim,
                     pair_attn_size,
                     pair_attn_heads,
                     pair_drop_ratio,
                     False)
            for _ in range(self.inter_blocks)
        ])

        self.poc_atom_linear = nn.Linear(node_embed_dim, edge_embed_dim)
        self.mol_atom_linear = nn.Linear(node_embed_dim, edge_embed_dim)



        # Affinity Output
        final_dim = hidden_dim
        # final FFN
        self.final_ln = nn.LayerNorm(final_dim)
        self.affinity_proj = PositionwiseFeedForward(final_dim, ffn_dim, d_out=1, dropout=dropout_rate)
        # 1. Pose-Selection & Affinity
        if self.pose_sel_mode:
            self.out_pose_sel_proj = PositionwiseFeedForward(final_dim, ffn_dim, d_out=1, dropout=dropout_rate)
        elif self.energy_mode:
            # 2. G-Score training
            ####
            # VinaScore
            energy_output_folder = args['energy_output_folder'] if 'energy_output_folder' in args else ''
            self.VinaScoreHead = VinaScoreHead(hidden_dim, self.hparams['args']['node_featurizer'], dropout_rate,
                                               energy_output_folder=energy_output_folder,
                                               edge_output_layer=args[
                                                   'edge_output_layer'] if 'edge_output_layer' in args else True)
            # Auxiliary Task
            self.AtomTypeHead = AtomHead(hidden_dim, 29 * 2, dropout_rate)
            ######
            # Logger for g_score training
            self.add_metric('g_score')
            self.add_metric('g_score_pos')  # for review only
            self.add_metric('atom_loss')
            # debug set task0's weight to 0
            self.loss_fn[0][1] = 0.  # affinity
            self.loss_fn[2][1] = 0.  # gscore_pos
        # Ablation Study
        if 'intra_encoder' in args:
            self.with_intra_encoder = args['intra_encoder']
        else:
            self.with_intra_encoder = True
        if 'inter_encoder' in args:
            self.with_inter_encoder = args['inter_encoder']
        else:
            self.with_inter_encoder = True
        if 'attention_mask' in args:
            self.with_attention_mask = args['attention_mask']
        else:
            self.with_attention_mask = True
        # multi-steps
        self.decoder_step = 1

    def forward(self, batched_data, perturb=None, istrain=True):
        # Step1. Preprocessing Embedding
        node_feats = self.complex_feat_layer(batched_data)  # [b, n, d]
        intra_edge_feats = self.complex_feat_layer.edge_feat(batched_data['intra_D'], batched_data)  # [b, h, n, n]

        data_x = batched_data["x"]  # (B, N, num_node_features)
        padding_mask_atom = (data_x[:, :, 0]).eq(0)  # (B, N)，若 x[:, :, 0]==0 -> padding
        padding_mask_cls = torch.zeros((data_x.size(0), 1),
                                       device=data_x.device,
                                       dtype=padding_mask_atom.dtype)
        padding_mask = torch.cat((padding_mask_cls, padding_mask_atom), dim=1)
        # => (B, N+1)

        # transformer

        node_out, edge_out = self.encoder(
            node_feats,  # (B, N+1, hidden_dim)
            padding_mask=padding_mask,  # (B, N+1)
            edge_repr=intra_edge_feats  # (B, N+1, N+1, hidden_dim)
        )


        # print(node_out)
        # print(edge_out)
        # print(node_out.shape)
        # print(edge_out.shape)

        # 1. 从 encoder 输出中去除 CLS 节点（拆分操作应在无 CLS 输出上进行）
        node_outwithoutcls = node_out[:, 1:, :]  # [B, N_total, hidden_dim]
        # 这里要 clone，避免与 edge_out 共享底层 storage
        edge_outwithoutcls = edge_out[:, 1:, 1:, :].clone()  # [B, N_total, N_total, hidden_dim] + .clone()

        # 2. 计算当前批次中蛋白和配体固定的 pad 尺寸（全批次最大值）
        fixed_pocket_num = int(batched_data['pocket_len'].max().item())
        fixed_ligand_num = int(batched_data['ligand_len'].max().item())

        # 3. 利用拆分函数对无CLS的 node_out 和 edge_out 进行切分，得到蛋白、配体部分及各自 mask
        (pocket_encoder_rep, ligand_encoder_rep,
         pocket_encoder_pair_rep, ligand_encoder_pair_rep,
         z_mask, pocket_mask_2d, ligand_mask_2d) = split_gaibind_output_fixed(
            node_outwithoutcls, edge_outwithoutcls, fixed_pocket_num, fixed_ligand_num, batched_data
        )

        # 4. 构造蛋白–配体交互张量 z（蛋白在前、配体在后），形状 [B, fixed_pocket_num, fixed_ligand_num, hidden_dim]
        from gaibind.model.transformer.graphormer.utils_nan import log_debug
        log_debug(f"构造配体-蛋白交互张量 - 样本ID: {batched_data['pdb'][0]}")
        pocket_encoder_rep = detect_nan(pocket_encoder_rep, "pocket_encoder_rep_before_einsum")
        ligand_encoder_rep = detect_nan(ligand_encoder_rep, "ligand_encoder_rep_before_einsum")
        
        z = torch.einsum("bik,bjk->bijk", pocket_encoder_rep, ligand_encoder_rep)
        z = detect_nan(z, "z_after_einsum_before_mlp")
        
        z = self.mlp_z(z)
        z = detect_nan(z, "z_after_mlp")

        # 5. 更新 edge_outwithoutcls 中蛋白–配体区域：对每个样本只更新实际有效区域
        B = edge_outwithoutcls.size(0)
        for b in range(B):
            p_len = int(batched_data['pocket_len'][b].item())  # 实际蛋白节点数（<= fixed_pocket_num）
            l_len = int(batched_data['ligand_len'][b].item())  # 实际配体节点数（<= fixed_ligand_num）
            # 在 edge_outwithoutcls 中蛋白区域占据索引 [0 : fixed_pocket_num]，
            # 配体区域占据索引 [fixed_pocket_num : fixed_pocket_num+fixed_ligand_num]
            # 我们仅更新实际有效区域，即蛋白的前 p_len 行和配体区域的前 l_len 列
            edge_outwithoutcls[b, :p_len, fixed_pocket_num:fixed_pocket_num + l_len, :] = z[b, :p_len, :l_len, :]

        # 6. 如果 task_layer 需要带有 CLS 节点的 edge_out，则将更新后的 edge_outwithoutcls 拼接回去
        # 假设原始 edge_out 的第 0 行和第 0 列（对应 CLS）保持不变
        edge_out_new = edge_out.clone()  # [B, 1+p_total, 1+p_total, hidden_dim]
        edge_out_new[:, 1:, 1:] = edge_outwithoutcls  # 用更新后的无CLS部分替换
        # debug_tensor(edge_out, "edge_out")
        # debug_tensor(edge_out_new, "edge_out_new")
        # 7. 调用 task_layer，传入带有 CLS 的 node_out 和更新后的 edge_out_new
        final = self.task_layer(node_out, edge_out_new, batched_data)
        return final

        # #  得到complex pair表示
        # mol_encoder_rep = self.mol_atom_linear(ligand_encoder_pair_rep)
        # pocket_encoder_rep = self.poc_atom_linear(pocket_encoder_rep)
        # print(mol_encoder_rep)
        # print(pocket_encoder_rep)
        # print(mol_encoder_rep.shape)
        # print(pocket_encoder_rep.shape)
        #
        #
        #
        #
        #
        #
        #
        #
        # inter_attn_bias = self.complex_feat_layer.wrap_bias(batched_data['attn_bias'])
        # if self.energy_mode:
        #     inter_edge = intra_edge_feats
        # else:
        #     inter_edge = self.complex_feat_layer.edge_feat(batched_data['D'],
        #                                                    batched_data)
        #     # [b, h, n, n], Using Pose's inter distance or not
        # ####
        # if self.with_attention_mask:
        #     # Step2. Intra-Transformer, # Because the model can't distinguish different between two same type atom
        #     intra_node, intra_edge, intra_attn_bias = node_feats, intra_edge_feats, inter_attn_bias.clone()
        #     intra_attn_bias[:, :, 1:, 1:].masked_fill_(batched_data['pair_mask'].permute(0, 3, 1, 2), float('-inf'))
        #     # Intra-blocks
        #     if self.with_intra_encoder:
        #         for i in range(len(self.intra_encoder)):
        #             intra_node, _ = self.intra_encoder[i](intra_node, intra_edge, intra_attn_bias)
        #     #####
        #     # Step3. Inter-Transformer
        #     # Inter-blocks
        #     inter_node = intra_node
        #     if self.with_inter_encoder:
        #         for j in range(self.decoder_step):
        #             for i in range(len(self.inter_encoder)):
        #                 inter_node, inter_edge = self.inter_encoder[i](inter_node, inter_edge, inter_attn_bias)
        #     else:
        #         # at least predict one time of the inter_edge, or it will produce Nan Tensor
        #         inter_node, inter_edge = self.intra_encoder[i](inter_node, inter_edge, inter_attn_bias)
        # else:
        #     # Normal Graphformer
        #     intra_node, intra_edge, intra_attn_bias = node_feats, intra_edge_feats, inter_attn_bias.clone()
        #     for i in range(len(self.intra_encoder)):
        #         intra_node, intra_edge = self.intra_encoder[i](intra_node, intra_edge, intra_attn_bias)
        #     inter_node, inter_edge = intra_node, intra_edge
        # ######
        # final = self.task_layer(inter_node, inter_edge, batched_data)
        # return final

    def task_layer(self, output_node, output_edge, batched_data):
        # Step4. Pooling Graph-level output
        vn_node = self.final_ln(output_node[:, 0, :])
        
        # 使用新的检测函数
        vn_node = detect_nan(vn_node, "vn_node_before_affinity")
        
        affinity = self.affinity_proj(vn_node)  # affinity must be > 0.
        
        # 检测affinity
        affinity = detect_nan(affinity, "affinity_output")
        
        ######
        final = [affinity]
        # Step5. Pose-Prediction-AUC-task
        if self.pose_sel_mode:
            pose_logits = self.out_pose_sel_proj(vn_node)
            final.append(pose_logits)
        elif self.energy_mode:
            try:
                # Step6, G-Score
                from gaibind.model.transformer.graphormer.utils_nan import log_debug
                log_debug("Calling VinaScoreHead...")
                outputs = self.VinaScoreHead(output_node, output_edge, batched_data)
                _, gscore_loss, gscore_pos_loss = outputs
                log_debug(f"VinaScoreHead返回 - gscore_loss: {gscore_loss.item() if not torch.isnan(gscore_loss).any() else 'NaN'}, gscore_pos_loss: {gscore_pos_loss.item() if not torch.isnan(gscore_pos_loss).any() else 'NaN'}")
                final.append(gscore_loss)
                final.append(gscore_pos_loss)
                # Step7. Auxiliary tasks
                # Predict Atom Type
                atom_loss = self.AtomTypeHead(output_node, batched_data['x'])
                log_debug(f"AtomTypeHead返回 - atom_loss: {atom_loss.item() if not torch.isnan(atom_loss).any() else 'NaN'}")
                final.append(atom_loss)
            except Exception as e:
                log_debug(f"task_layer中发生异常: {e}")
                import traceback
                error_trace = traceback.format_exc()
                log_debug(f"异常堆栈: {error_trace}")
                # 返回零损失以避免训练中断
                final.append(torch.tensor(0.0, device=output_node.device))
                final.append(torch.tensor(0.0, device=output_node.device))
                final.append(torch.tensor(0.0, device=output_node.device))
        # MARK: Final=[affinity, pose_selection, gscore_loss, gscore_pos_loss, atom_loss]
        return final

    @staticmethod
    def add_model_specific_args(args):
        parser = args.add_argument_group("GAIBind")
        # dim
        parser.add_argument('--n_layers', type=int, default=6)
        parser.add_argument('--num_heads', type=int, default=8)
        parser.add_argument('--hidden_dim', type=int, default=128)
        parser.add_argument('--ffn_scale', type=int, default=4)
        # drop
        parser.add_argument('--intput_dropout_rate', type=float, default=0.)
        parser.add_argument('--dropout_rate', type=float, default=0.2)
        parser.add_argument('--attention_dropout_rate', type=float, default=0.2)
        # special
        parser.add_argument('--attention_kd', type=int, default=0)
        # RBF
        parser.add_argument('--rbf_K', type=int, default=128)
        parser.add_argument('--rbf_cutoff', type=float, default=10.)
        # Ablation study
        parser.add_argument('--intra_encoder', type=bool, default=True)
        parser.add_argument('--inter_encoder', type=bool, default=True)
        parser.add_argument('--attention_mask', type=bool, default=True)
        parser.add_argument('--edge_output_layer', type=bool, default=True)

        # common used parameters
        SBDD.add_lr_parameters(parser)
        return args


if __name__ == '__main__':
    from utils.parser import get_args
    from data.data_process import GraphDataModule

    args = get_args()
    args['debug'] = True
    args['inference'] = True
    # dataset
    args['work_path'] = './data/poses'
    args['data_path'] = './data/train/100.csv'
    args['energy_mode'] = True

    dm = GraphDataModule(args, istrain=False)
    dm.setup()
    dataloader = dm.test_dataloader()
    # model
    model = GAIBind(args)
    for items in dataloader:
        x = items[0]
        b, n = x['x'].size()[:2]
        print(x['target'])
        # forward
        y_hat = model(x)
        ######SE(3)-Test#####
        # added fake coords to input
        # R = rot(*torch.rand(3))
        # T = torch.randn(1, 3)
        # coords = torch.randn([b, n, 3], dtype=torch.float)
        # 1. test
        # x['xyz'] = coords
        # y_hat, x_new1 = model(x)
        # 2. test with rot & translation
        # x['xyz'] = coords @ R + T
        # y_hat2, x_new2 = model(x)
        # # 3. verified SE3
        # print("Coords1", x_new1[0, :10, :])
        # print("Coords2", x_new2[0, :10, :])
        # rot_T_x_new1 = x_new1 @ R + T
        # print("R + T -> x_new1", rot_T_x_new1[0, :10, :])
        break

    print("Test DONE.")