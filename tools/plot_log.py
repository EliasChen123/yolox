import os
import re
import matplotlib.pyplot as plt

def parse_and_plot(log_file='log.txt', output_dir='loss_pic'):
    # 1. 环境准备
    if not os.path.exists(log_file):
        print(f"错误: 未找到文件 {log_file}")
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")

    # 2. 定义数据结构
    
    # A. 训练数据的关键词 (出现频率高，每行都有)
    train_keys = [
        'total_loss', 'iou_loss', 'l1_loss', 'conf_loss', 'cls_loss', 
        'rot_loss', 'trn_xy_loss', 'trn_xyz_loss', 'adds_loss', 'lr'
    ]
    train_data = {key: [] for key in train_keys}

    # B. 评估数据的关键词映射 (出现频率低，一轮一次)
    # 格式: "保存的文件名": "日志中识别该行的唯一特征字符串"
    eval_map_coco = {
        "AP_IoU0.50_0.95_area_all": "Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]",
        "AP_IoU0.50_area_all":      "Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ]",
        "AP_IoU0.75_area_all":      "Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ]",
        "AP_area_small":            "Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ]",
        "AP_area_medium":           "Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]",
        "AP_area_large":            "Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ]",
        "AR_maxDets_1":             "Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ]",
        "AR_maxDets_10":            "Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ]",
        "AR_maxDets_100":           "Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ]",
        "AR_area_small":            "Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ]",
        "AR_area_medium":           "Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ]",
        "AR_area_large":            "Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ]"
    }
    
    # 存放评估数据
    eval_data = {key: [] for key in eval_map_coco.keys()}
    
    # 额外的自定义误差指标 (动态添加)
    custom_eval_keys = set() 

    # 3. 读取并解析日志
    print("开始解析日志...")
    with open(log_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        
        # --- 解析 A: 训练 Loss 数据 ---
        if 'total_loss' in line:
            for key in train_keys:
                # 匹配 key: 1.234 或 1.234e-5
                pattern = f"{key}:\s*([0-9\.]+e?[+\-]?[0-9]*)"
                match = re.search(pattern, line)
                if match:
                    try:
                        train_data[key].append(float(match.group(1)))
                    except: pass
        
        # --- 解析 B: COCO 评估数据 ---
        # 通过检查行中是否包含特定的特征字符串来区分
        if 'Average Precision' in line or 'Average Recall' in line:
            for name, signature in eval_map_coco.items():
                # 移除日志行中多余的空格进行比较会更稳健，但这里直接用in匹配
                # 关键是提取等号后面的数字
                if signature.split('|')[0].strip() in line and signature.split('|')[-1].split(']')[0].strip() in line:
                    # 尝试提取等号后的数字
                    try:
                        value_str = line.split('=')[-1].strip()
                        value = float(value_str)
                        eval_data[name].append(value)
                    except: pass

        # --- 解析 C: 自定义误差数据 (mean_xxx_error) ---
        if line.startswith('mean_') and '_error' in line:
            # 格式: mean_cross_angle_deg_error:0.7923...
            try:
                parts = line.split(':')
                if len(parts) == 2:
                    k = parts[0].strip()
                    v = float(parts[1].strip())
                    
                    if k not in eval_data:
                        eval_data[k] = []
                        custom_eval_keys.add(k)
                    eval_data[k].append(v)
            except: pass

    # 4. 绘图函数
    def plot_single(name, values, x_label, color='blue'):
        if not values:
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(values) + 1), values, label=name, color=color, linewidth=1.5, marker='.')
        
        # >>>>>>>>>> 核心修改开始 <<<<<<<<<<
        # 针对 total_loss 强制限制 Y 轴范围为 0-5
        if name == 'total_loss':
            plt.ylim(0, 4)
        # >>>>>>>>>> 核心修改结束 <<<<<<<<<<

        plt.title(f'{name} Curve', fontsize=14)
        plt.xlabel(x_label, fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        
        # 保存文件名处理 (替换不合法字符)
        safe_name = name.replace(' ', '_')
        save_path = os.path.join(output_dir, f'{safe_name}.png')
        plt.savefig(save_path, dpi=100)
        plt.close()
        print(f"已保存: {save_path}")

    # 5. 执行绘制
    print("--- 正在绘制训练 Loss ---")
    for key, val in train_data.items():
        plot_single(key, val, x_label='Training Steps', color='#1f77b4') # 蓝色系

    print("--- 正在绘制评估 Metrics ---")
    for key, val in eval_data.items():
        plot_single(key, val, x_label='Evaluation Rounds', color='#ff7f0e') # 橙色系

    print("所有图表处理完毕！")
if __name__ == "__main__":
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_path = os.path.join(ROOT_DIR, 'YOLOX_outputs', 'yolox_x_object_pose', 'train_log.txt')
    output_path = os.path.join(ROOT_DIR, 'loss_pic')
    parse_and_plot(log_file=log_path, output_dir=output_path)