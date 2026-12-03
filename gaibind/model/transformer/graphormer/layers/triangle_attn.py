import torch
import torch.nn as nn
from gaibind.model.transformer.graphormer.utils_nan import detect_nan
import torch.nn.functional as F


def debug_tensor(tensor: torch.Tensor, name="tensor"):
    if not (tensor.dtype.is_floating_point or tensor.dtype.is_complex):
        # 如果是 bool、int 等，把它转成 float
        tensor = tensor.float()

    if torch.isnan(tensor).any():
        print(f"{name} contains NaN!")
    if torch.isinf(tensor).any():
        print(f"{name} contains Inf!")

    # 剩余统计都用浮点
    print(
        f"{name} stats: "
        f"min={tensor.min().item():.4f}, "
        f"max={tensor.max().item():.4f}, "
        f"mean={tensor.mean().item():.4f}, "
        f"std={tensor.std().item():.4f}"
    )


class Mol2Pair(nn.Module):
    def __init__(self, pair_dim, hidden_dim):
        super().__init__()
        self.layernorm = nn.LayerNorm(pair_dim)
        self.layernorm_hidden = nn.LayerNorm(hidden_dim)
        
        self.gate_linear1 = nn.Linear(pair_dim, hidden_dim)
        self.gate_linear2 = nn.Linear(pair_dim, hidden_dim)
        self.linear1 = nn.Linear(pair_dim, hidden_dim)
        self.linear2 = nn.Linear(pair_dim, hidden_dim)
        
        self.end_gate = nn.Linear(pair_dim, pair_dim)
        self.liner_after_sum = nn.Linear(hidden_dim, pair_dim)
        
    def forward(self, z, z_mask, pocket_pair, mol_pair):
        z_mask = z_mask.unsqueeze(-1)
        z = self.layernorm(z) #z of shape B * L * L * D
    
        pocket_pair = self.layernorm(pocket_pair)
        mol_pair = self.layernorm(mol_pair)
        
        
        ab1 = self.gate_linear1(z).sigmoid() * self.linear1(z) * z_mask
        ab2 = self.gate_linear2(z).sigmoid() * self.linear2(z) * z_mask
        pocket_pair = self.gate_linear2(pocket_pair).sigmoid() * self.linear2(pocket_pair)
        mol_pair = self.gate_linear1(mol_pair).sigmoid() * self.linear1(mol_pair)

        block1 = torch.einsum("bikc,bkjc->bijc", pocket_pair, ab1)
        block2 = torch.einsum("bikc,bjkc->bijc", ab2, mol_pair)
        z = self.end_gate(z).sigmoid() * self.liner_after_sum(self.layernorm_hidden(block1+block2)) * z_mask
    
        return z


class PairAxisAttention(nn.Module):
   
    def __init__(self, pair_dim=128, attention_head_size=32, num_attention_heads=4, row_attn=True):
        super().__init__()
        self.row_attn = row_attn
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = attention_head_size
        self.all_head_size = self.num_attention_heads * self.attention_head_size
       

        self.layernorm = nn.LayerNorm(pair_dim)

        self.linear_q = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_k = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_v = nn.Linear(pair_dim, self.all_head_size, bias=False)

        self.g = nn.Linear(pair_dim, self.all_head_size)
        self.final_linear = nn.Linear(self.all_head_size, pair_dim)

    def reshape_last_dim(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, z, z_mask):
        if not self.row_attn:
            z = z.transpose(1, 2)
            z_mask = z_mask.transpose(1, 2)
        
        z = self.layernorm(z)
        p_length = z.shape[1]
        batch_n = z.shape[0]
        
        z_mask_i = z_mask.view((batch_n, p_length, 1, 1, -1))
        attention_mask_i = (1e9 * (z_mask_i.float() - 1.))
        
        q = self.reshape_last_dim(self.linear_q(z)) * (self.attention_head_size**(-0.5))
        k = self.reshape_last_dim(self.linear_k(z))
        v = self.reshape_last_dim(self.linear_v(z))
        weights = torch.einsum('biqhc,bikhc->bihqk', q, k) + attention_mask_i
        
        weights = nn.Softmax(dim=-1)(weights)
       
        weighted_avg = torch.einsum('bihqk,bikhc->biqhc', weights, v)
        z = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg
        
        new_output_shape = z.size()[:-2] + (self.all_head_size,)
        z = z.view(*new_output_shape)

        z = self.final_linear(z) * z_mask.unsqueeze(-1)
        
        if not self.row_attn:
            z = z.transpose(1, 2)
        return z



class PairAxisAttention_new_new_new(nn.Module):
   
    def __init__(self, pair_dim=128, attention_head_size=32, num_attention_heads=4, row_attn=True):
        super().__init__()
        self.row_attn = row_attn
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = attention_head_size
        self.all_head_size = self.num_attention_heads * self.attention_head_size
       

        self.layernorm = nn.LayerNorm(pair_dim)

        self.linear_q = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_k = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_v = nn.Linear(pair_dim, self.all_head_size, bias=False)

        self.g = nn.Linear(pair_dim, self.all_head_size)
        self.final_linear = nn.Linear(self.all_head_size, pair_dim)

    def reshape_last_dim(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, z, z_mask):
        if not self.row_attn:
            z = z.transpose(1, 2)
            z_mask = z_mask.transpose(1, 2)
        
        z = self.layernorm(z)
        p_length = z.shape[1]
        batch_n = z.shape[0]
        
        z_mask_i = z_mask.view((batch_n, p_length, 1, 1, -1))
        attention_mask_i = (1e9 * (z_mask_i.float() - 1.))
        
        q = self.reshape_last_dim(self.linear_q(z)) * (self.attention_head_size**(-0.5))
        k = self.reshape_last_dim(self.linear_k(z))
        v = self.reshape_last_dim(self.linear_v(z))
        
        weights_1 = torch.einsum('biqhc,bikhc->bihqk', q, k) + attention_mask_i
        weights_1 = nn.Softmax(dim=-1)(weights_1)
        weighted_avg_1 = torch.einsum('bihqk,bikhc->biqhc', weights_1, v)
        z_1 = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg_1
        
        weights_2 = torch.einsum('biqhc,bikhc->bihqk', q.transpose(1, 2), k.transpose(1, 2)) + attention_mask_i.transpose(1, 4)
        weights_2 = nn.Softmax(dim=-1)(weights_2)
        weighted_avg_2 = torch.einsum('bihqk,bikhc->biqhc', weights_2, v.transpose(1, 2))
        z_2 = self.reshape_last_dim(self.g(z.transpose(1,2))).sigmoid() * weighted_avg_2
        
        z = z_1 + z_2.transpose(1,2)

        new_output_shape = z.size()[:-2] + (self.all_head_size,)
        z = z.view(*new_output_shape)

        z = self.final_linear(z) * z_mask.unsqueeze(-1)
        
        if not self.row_attn:
            z = z.transpose(1, 2)
        return z



class MolTriangleUpdate(nn.Module):
    def __init__(self, pair_dim, hidden_dim):
        super().__init__()
        
        self.layernorm = nn.LayerNorm(pair_dim, eps=1e-5)
        self.layernorm_hidden = nn.LayerNorm(hidden_dim, eps=1e-5)
        
        self.gate_linear1 = nn.Linear(pair_dim, hidden_dim)
        self.gate_linear2 = nn.Linear(pair_dim, hidden_dim)
        self.linear1 = nn.Linear(pair_dim, hidden_dim)
        self.linear2 = nn.Linear(pair_dim, hidden_dim)
        
        self.end_gate = nn.Linear(pair_dim, pair_dim)
        self.liner_after_sum = nn.Linear(hidden_dim, pair_dim)
        
    def forward(self, z, z_mask):
        z_mask = z_mask.unsqueeze(-1)
        
        # 检查并修复输入
        z = detect_nan(z, "MolTriangleUpdate_input")
        
        # 应用LayerNorm
        z = self.layernorm(z) #z of shape B * L * L * D
        
        # 计算并检查第一分支
        ab1_raw = torch.clamp(self.linear1(z), min=-10.0, max=10.0)
        ab1_gate = torch.sigmoid(self.gate_linear1(z))
        
        ab1_raw = detect_nan(ab1_raw, "MolTriangleUpdate_ab1_raw")
        ab1_gate = detect_nan(ab1_gate, "MolTriangleUpdate_ab1_gate")
        
        # 计算ab1
        ab1 = ab1_gate * ab1_raw * z_mask
        ab1 = torch.clamp(ab1, min=-15.0, max=15.0)  # 限制ab1的范围
        
        # 计算并检查第二分支
        ab2_raw = torch.clamp(self.linear2(z), min=-10.0, max=10.0)
        ab2_gate = torch.sigmoid(self.gate_linear2(z))
        
        ab2_raw = detect_nan(ab2_raw, "MolTriangleUpdate_ab2_raw")
        ab2_gate = detect_nan(ab2_gate, "MolTriangleUpdate_ab2_gate")
        
        # 计算ab2
        ab2 = ab2_gate * ab2_raw * z_mask
        ab2 = torch.clamp(ab2, min=-15.0, max=15.0)  # 限制ab2的范围
        
        # 执行einsum并检查
        try:
            # 先标准化输入，避免einsum产生过大的值
            ab1_norm = torch.nn.functional.normalize(ab1, dim=-1)
            ab2_norm = torch.nn.functional.normalize(ab2, dim=-1)
            
            block1 = torch.einsum("bikc,bjkc->bijc", ab1_norm, ab2_norm)
            block2 = torch.einsum("bkic,bkjc->bijc", ab1_norm, ab2_norm)
            
            # 恢复原始尺度但限制范围
            scale_factor = (ab1.abs().mean() * ab2.abs().mean()).detach()
            block1 = block1 * scale_factor
            block2 = block2 * scale_factor
            
            # 检查einsum结果
            block1 = detect_nan(block1, "MolTriangleUpdate_block1_after_einsum")
            block2 = detect_nan(block2, "MolTriangleUpdate_block2_after_einsum")
            
            # 限制结果范围
            block1 = torch.clamp(block1, min=-100.0, max=100.0)
            block2 = torch.clamp(block2, min=-100.0, max=100.0)
            
            block = block1 + block2
            block = torch.clamp(block, min=-150.0, max=150.0)  # 防止溢出
            
        except Exception as e:
            print(f"# [MolTriangleUpdate] Error in einsum: {e}")
            # 创建安全的fallback值
            shape = list(ab1.shape)
            shape[1], shape[2] = shape[2], shape[1]  # 交换第2、3维度以匹配输出形状
            block = torch.zeros(shape, device=ab1.device)
        
        # 最终变换并检查
        block_normed = self.layernorm_hidden(block)
        block_normed = torch.clamp(block_normed, min=-10.0, max=10.0)
        block_normed = detect_nan(block_normed, "MolTriangleUpdate_block_after_ln")
        
        end_gate = torch.sigmoid(self.end_gate(z))
        end_gate = detect_nan(end_gate, "MolTriangleUpdate_end_gate")
        
        after_sum = self.liner_after_sum(block_normed)
        after_sum = torch.clamp(after_sum, min=-15.0, max=15.0)
        after_sum = detect_nan(after_sum, "MolTriangleUpdate_after_sum")
        
        # 计算最终输出
        z_out = end_gate * after_sum * z_mask
        z_out = torch.clamp(z_out, min=-20.0, max=20.0)  # 最终输出的额外保护
        
        # 检查最终输出
        z_out = detect_nan(z_out, "MolTriangleUpdate_final_output")
        
        return z_out


class MolTriangleAttention(nn.Module):
   
    def __init__(self, pair_dim=128, attention_head_size=32, num_attention_heads=4):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = attention_head_size
        self.all_head_size = self.num_attention_heads * self.attention_head_size
       
        # 适度增加eps值以提高稳定性
        self.layernorm = nn.LayerNorm(pair_dim, eps=1e-5)

        self.linear_q = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_k = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_v = nn.Linear(pair_dim, self.all_head_size, bias=False)
        
        self.attn_bias = nn.Linear(pair_dim, self.num_attention_heads, bias=False)

        self.g = nn.Linear(pair_dim, self.all_head_size)
        self.final_linear = nn.Linear(self.all_head_size, pair_dim)

    def reshape_last_dim(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, z, z_mask):
        # 检测输入张量
        z = detect_nan(z, "MolTriangleAttention_input")
        z_mask = detect_nan(z_mask, "MolTriangleAttention_mask")
        
        # 确保掩码外的值为0
        z_mask_expanded = z_mask.unsqueeze(-1)
        z = z * z_mask_expanded
        
        try:
            z = self.layernorm(z)
            z = detect_nan(z, "MolTriangleAttention_after_ln")
            
            p_length = z.shape[1]
            batch_n = z.shape[0]
            
            z_mask_i = z_mask.view((batch_n, p_length, 1, 1, -1))
            # 使用适当的掩码值
            attention_mask_i = (1e9 * (z_mask_i.float() - 1.))
            
            # 计算查询、键、值向量
            q_raw = self.linear_q(z)
            q_raw = detect_nan(q_raw, "MolTriangleAttention_q_raw")
            
            k_raw = self.linear_k(z)
            k_raw = detect_nan(k_raw, "MolTriangleAttention_k_raw")
            
            v_raw = self.linear_v(z)
            v_raw = detect_nan(v_raw, "MolTriangleAttention_v_raw")
            
            # 注意力偏置
            attn_bias = self.attn_bias(z).permute(0, 3, 1, 2).unsqueeze(-4).contiguous()
            attn_bias = detect_nan(attn_bias, "MolTriangleAttention_attn_bias")
            
            # 将张量重塑为多头格式
            q = self.reshape_last_dim(q_raw) * (self.attention_head_size**(-0.5))
            k = self.reshape_last_dim(k_raw)
            v = self.reshape_last_dim(v_raw)
            
            # 计算注意力权重 - 这是关键操作，容易出现数值问题
            weights_1 = torch.einsum('biqhc,bikhc->bihqk', q, k)
            # 只在einsum结果上添加clamp以确保数值稳定
            weights_1 = torch.clamp(weights_1, min=-30.0, max=30.0)
            weights_1 = detect_nan(weights_1, "MolTriangleAttention_weights_1")
            
            q_t = q.transpose(1, 2)
            k_t = k.transpose(1, 2)
            weights_2 = torch.einsum('biqhc,bikhc->bihqk', q_t, k_t)
            # 只在einsum结果上添加clamp以确保数值稳定
            weights_2 = torch.clamp(weights_2, min=-30.0, max=30.0)
            weights_2 = detect_nan(weights_2, "MolTriangleAttention_weights_2")
            
            # 添加注意力偏置和掩码
            weights = weights_1 + weights_2 + attn_bias + attn_bias.transpose(-1, -2) + attention_mask_i
            # softmax前处理极端值，这是另一个关键点
            weights = torch.clamp(weights, min=-1e9, max=1e9)
            weights = detect_nan(weights, "MolTriangleAttention_weights_before_softmax")
            
            # 使用softmax
            weights = F.softmax(weights, dim=-1)
            weights = detect_nan(weights, "MolTriangleAttention_weights_after_softmax")
            
            # 注意力计算
            v_combined = v + v.transpose(1, 2)
            weighted_avg = torch.einsum('bihqk,bikhc->biqhc', weights, v_combined)
            # 出现问题较少，不需要clamp
            weighted_avg = detect_nan(weighted_avg, "MolTriangleAttention_weighted_avg")
            
            # 计算门控机制输出
            gate = torch.sigmoid(self.g(z))
            gate = detect_nan(gate, "MolTriangleAttention_gate")
            gate_reshaped = self.reshape_last_dim(gate)
            
            # 应用门控
            z = gate_reshaped * weighted_avg
            
            # 重塑并应用最终线性变换
            new_output_shape = z.size()[:-2] + (self.all_head_size,)
            z = z.view(*new_output_shape)
            
            # 最终的线性变换也是可能出现问题的地方
            z = self.final_linear(z)
            # 最终结果添加适度的clamp
            z = torch.clamp(z, min=-100.0, max=100.0)
            z = z * z_mask_expanded  # 再次应用掩码
            
            # 最终检查
            z = detect_nan(z, "MolTriangleAttention_output")
            
        except Exception as e:
            print(f"# [MolTriangleAttention] 错误：{e}")
            # 创建安全的fallback值
            z = torch.zeros_like(z)
        
        return z



class Transition(nn.Module):
    def __init__(self, embedding_channels=256, n=2):
        super().__init__()
        self.layernorm = nn.LayerNorm(embedding_channels)
        self.linear1 = nn.Linear(embedding_channels, n*embedding_channels)
        self.linear2 = nn.Linear(n*embedding_channels, embedding_channels)
    def forward(self, z):
        z = self.layernorm(z)
        z = self.linear2((self.linear1(z)).relu())
        return z



class PairUpdate(nn.Module):
    def __init__(self, pair_dim, hidden_dim, attn_size, attn_heads, drop_ratio):
        super().__init__()
        self.triangle_update = Mol2Pair(pair_dim, hidden_dim) 
        self.rowwise_attn = PairAxisAttention_new_new_new(pair_dim, attn_size, attn_heads) 
        self.dropout = nn.Dropout2d(p=drop_ratio)
        self.transition = Transition(pair_dim, n=2)
    def forward(self, z, z_mask, pocket_pair, mol_pair):
        z = z + self.dropout(self.triangle_update(z, z_mask, pocket_pair, mol_pair))
        z = z + self.dropout(self.rowwise_attn(z, z_mask))
        z = self.transition(z)
        return z
        
        
class Pair2mol(nn.Module):
    def __init__(self, pair_dim, hidden_dim, attn_size, attn_heads, dropout=0.2, pocket=True):
        super().__init__()
        self.pocket = pocket
        self.norm_z = nn.LayerNorm(pair_dim)
        self.drop_ratio = dropout
        self.dropout = nn.Dropout2d(p=self.drop_ratio)
        
        self.gate_linear1 = nn.Linear(pair_dim, hidden_dim)
        self.linear1 = nn.Linear(pair_dim, hidden_dim)

        self.update_norm = nn.LayerNorm(hidden_dim)
        self.update_linear = nn.Linear(hidden_dim, pair_dim)
        self.gate_mol_pair = nn.Linear(pair_dim, pair_dim)
        
        self.triangle_update = MolTriangleUpdate(pair_dim, pair_dim)
        self.triangle_attn = MolTriangleAttention(pair_dim, attn_size, attn_heads)
        self.transition = Transition(pair_dim, n=2)
        
        
    def forward(self, mol_pair, mol_mask, z, z_mask):
        z_mask = z_mask.unsqueeze(-1)
        z = self.norm_z(z)
        #z=B*M*N*D, z_mask=B*M*N*1
        z = self.gate_linear1(z).sigmoid() * self.linear1(z) * z_mask
        
        if not self.pocket:
            scaling_factor=z_mask[:,:,0,0].sum(dim=1,keepdims=True).unsqueeze(-1).unsqueeze(-1)
            z_for_mol = torch.einsum("bmik,bmjk->bijk", z, z)/torch.sqrt(scaling_factor)
        else:
            scaling_factor=z_mask[:,0,:,0].sum(dim=1,keepdims=True).unsqueeze(-1).unsqueeze(-1)
            z_for_mol = torch.einsum("bimk,bjmk->bijk", z, z)/torch.sqrt(scaling_factor)
        
        del z
        z_for_mol = self.gate_mol_pair(mol_pair).sigmoid() * self.update_linear(self.update_norm(z_for_mol))
        mol_pair = mol_pair + self.dropout(z_for_mol)
        
        del z_for_mol
        mol_pair = mol_pair + self.dropout(self.triangle_update(mol_pair, mol_mask))
        mol_pair = mol_pair + self.dropout(self.triangle_attn(mol_pair, mol_mask))
        mol_pair = self.transition(mol_pair)
        
        return mol_pair