import os
import time
import torch
import torch.distributed as dist
import random

# =============== 全局配置开关 ================
# 这些设置可以调整NaN检测的强度和频率
# 如果训练速度太慢或内存不足，可以修改这些值

# 全局开关：完全开启/关闭NaN检测
ENABLE_NAN_DETECTION = True

# 检查频率(0.0-1.0)：0.01表示平均每100次调用只检查1次
# 降低此值可显著减少内存使用和提高训练速度
DETECTION_FREQUENCY = 0.01

# 设置哪些模块启用/禁用检测(可根据需要调整)
MODULE_DETECTION = {
    # 高频调用模块 - 降低检查密度
    "MolTriangleAttention": 0.01,  # 每1000次调用检查1次
    "MolTriangleUpdate": 0.01,      # 每100次调用检查1次
    "TransformerEncoder": 0.01,     # 每100次调用检查1次
    
    # 默认为None，表示使用全局频率DETECTION_FREQUENCY
    "default": None  
}

# 内存优化设置
DETECT_LARGE_TENSORS = False     # 是否检测大型张量（>10M元素）
LOG_TO_FILE = True               # 是否将检测日志写入文件
DEBUG_ENABLED = False            # 是否启用调试日志
# ===========================================

# 创建日志目录
log_dir = "/root/autodl-tmp"
os.makedirs(log_dir, exist_ok=True)

# 创建包含时间戳的日志文件名
timestamp = time.strftime("%Y%m%d_%H%M%S")
nan_log_file = f"{log_dir}/nan_detection_{timestamp}.log"

# 全局检查计数
global_check_count = 0
module_check_counts = {}
nan_detection_count = {}

# 日志缓冲区
log_buffer = []
last_flush_time = time.time()

# 初始化日志文件
try:
    if LOG_TO_FILE and (not dist.is_initialized() or dist.get_rank() == 0):
        with open(nan_log_file, "w") as f:
            f.write(f"NaN检测日志 - 开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"全局检测频率: {DETECTION_FREQUENCY*100:.4f}%\n")
            f.write("="*50 + "\n\n")
except:
    pass

def should_check(location_name):
    """决定是否应该检查当前张量"""
    if not ENABLE_NAN_DETECTION:
        return False
        
    # 提取模块名称(如"MolTriangleAttention_input"中的"MolTriangleAttention")
    module_name = location_name.split("_")[0] if "_" in location_name else "default"
    
    # 记录模块调用次数
    module_check_counts[module_name] = module_check_counts.get(module_name, 0) + 1
    
    # 获取模块的检测频率
    check_rate = MODULE_DETECTION.get(module_name, DETECTION_FREQUENCY)
    if check_rate is None:
        check_rate = DETECTION_FREQUENCY
        
    # 随机决定是否执行检查
    return random.random() < check_rate

def log_to_file(message):
    """将消息添加到日志缓冲区"""
    global log_buffer, last_flush_time
    
    if not LOG_TO_FILE:
        return
        
    log_buffer.append(message)
    
    # 每10秒或缓冲区达到100条消息时刷新
    current_time = time.time()
    if len(log_buffer) >= 100 or (current_time - last_flush_time) >= 10.0:
        flush_log_buffer()

def flush_log_buffer():
    """将缓冲区内容写入文件"""
    global log_buffer, last_flush_time
    
    if not log_buffer or not LOG_TO_FILE:
        return
        
    try:
        if dist.is_initialized() and dist.get_rank() != 0:
            log_buffer = []
            last_flush_time = time.time()
            return
            
        with open(nan_log_file, "a") as f:
            for message in log_buffer:
                f.write(message + "\n")
                
        log_buffer = []
        last_flush_time = time.time()
    except Exception:
        pass

def log_debug(message):
    """记录调试信息"""
    if not DEBUG_ENABLED or not LOG_TO_FILE:
        return
        
    try:
        if not dist.is_initialized() or dist.get_rank() == 0:
            log_to_file(f"[DEBUG] {time.strftime('%H:%M:%S')} - {message}")
    except:
        pass

def detect_nan(tensor, location_name="未知位置"):
    """检测张量中的NaN和Inf值
    
    优化版：使用采样和频率控制减少性能影响
    """
    global global_check_count, nan_detection_count
    
    # 快速返回条件
    if tensor is None or not should_check(location_name):
        return tensor
    
    # 增加全局检查计数
    global_check_count += 1
    
    # 使用torch.no_grad()避免创建计算图
    with torch.no_grad():
        # 对大型张量跳过检查或只进行采样检查
        if tensor.numel() > 10000000 and not DETECT_LARGE_TENSORS:  # >10M元素
            return tensor
            
        # 快速检查是否有问题
        try:
            has_nan_or_inf = not torch.isfinite(tensor).all().item()
            
            if has_nan_or_inf:
                # 更新计数
                if location_name not in nan_detection_count:
                    nan_detection_count[location_name] = 0
                nan_detection_count[location_name] += 1
                
                # 记录日志(限制每个位置最多记录3次)
                if nan_detection_count[location_name] <= 3:
                    log_to_file(f"[{time.strftime('%H:%M:%S')}] [{location_name}]: 检测到NaN/Inf值 (第{nan_detection_count[location_name]}次)")
                
                # 修复张量
                tensor = torch.nan_to_num(tensor, nan=0.0, posinf=1000.0, neginf=-1000.0)
        except Exception:
            # 静默失败，确保不影响训练过程
            pass
    
    return tensor

def print_nan_detection_summary():
    """打印NaN检测的统计摘要"""
    global nan_detection_count, global_check_count
    
    # 确保缓冲区内容被写入
    flush_log_buffer()
    
    try:
        if LOG_TO_FILE and (not dist.is_initialized() or dist.get_rank() == 0):
            summary = "\n" + "="*50 + "\n"
            summary += f"NaN检测统计信息 - 结束时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            summary += f"总检查次数: {global_check_count}\n"
            
            # 添加模块调用次数统计
            if module_check_counts:
                summary += "\n模块调用次数统计:\n"
                for module, count in sorted(module_check_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
                    summary += f"  {module}: {count}次\n"
            
            summary += "\n" + "="*50 + "\n"
            
            if not nan_detection_count:
                summary += "没有检测到NaN值\n"
            else:
                # 按出现次数排序
                sorted_locations = sorted(nan_detection_count.items(), key=lambda x: x[1], reverse=True)
                
                for location, count in sorted_locations:
                    summary += f"{location}: 出现{count}次\n"
                
                if sorted_locations:
                    summary += f"\n可能的问题来源是: {sorted_locations[0][0]}\n"
            
            summary += "="*50 + "\n"
            
            # 写入日志文件
            with open(nan_log_file, "a") as f:
                f.write(summary)
            
            # 终端打印简短摘要
            print(f"\n[NaN检测] 检查次数: {global_check_count}, 发现问题位置: {len(nan_detection_count)}")
            if nan_detection_count:
                top_issues = sorted(nan_detection_count.items(), key=lambda x: x[1], reverse=True)[:3]
                print(f"[NaN检测] 主要问题区域: {', '.join([f'{loc}({cnt}次)' for loc, cnt in top_issues])}")
            print(f"[NaN检测] 详细日志已保存到: {nan_log_file}")
    except Exception as e:
        print(f"写入NaN检测摘要时出错: {e}") 