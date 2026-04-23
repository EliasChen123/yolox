import os
import matplotlib.pyplot as plt
import json
import math
from tqdm import tqdm
import cv2
import numpy as np
import torch
from yolox.data.data_augment import preproc as preprocess
from yolox.utils import postprocess_object_pose

"""
trocar inference用于训练完yolox对图像进行6d pose预测
训练完成的模型路径在：
yolox根路径/YOLOX_outputs/yolox_s_object_pose/latest_ckpt.pth

模型输出的结果是：
box: 左上右下4个点
obj score: 是物体的分数
class score: 所属类别分数
rot: R1,R2共6个数
trn_xy: 偏移量xy
trn_z: 偏移量z

经过计算，返回的结果是：
box:左上右下4个点
score: trocar置信度得分
rot: R1,R2,R3构成的3x3旋转矩阵
trn_xyz: 偏移量xyz
"""


# -------------- 配置区域 --------------
model_type = "yolox-x" 
# model_weight = "./YOLOX_outputs/yolox_s_object_pose/last_epoch_ckpt.pth"
model_weight = "./YOLOX_outputs/yolox_x_object_pose/best_ckpt.pth"
current_dir = os.path.dirname(os.path.abspath(__file__))
target_dir = os.path.join(current_dir, "datasets", "bop_dataset", "val_pbr", "000000")
# target_dir = os.path.join(current_dir, "datasets", "test", "50")

# 图片目录
images_dir = os.path.join(target_dir, "rgb")
# images_dir = os.path.join(target_dir)
# 场景GT文件 (存放 R, T)
gt_file_path = os.path.join(target_dir, "scene_gt.json")
# 场景Info文件 (通常存放 bbox, 自动推导路径，如果文件名不同请手动修改)
gt_info_path = os.path.join(target_dir, "scene_gt_info.json")

output_dir = "./inference_eval_result"
score_thr = 0.2

camK = np.array([
    [626.166019129910,   0.0,              283.271956088453],
    [0.0,               625.644158156071,  272.599191565349],
    [0.0,               0.0,               1.0]
], dtype=np.float64)
# ------------------------------------------

os.makedirs(output_dir, exist_ok=True)

# --- 1. 加载 GT 数据 ---
gt_poses = {} # 存 R, T
gt_bboxes = {} # 存 BBox [x, y, w, h]

has_gt = False
if os.path.exists(gt_file_path):
    print(f"✅ 加载 GT Pose: {gt_file_path}")
    with open(gt_file_path, 'r') as f:
        gt_json = json.load(f)
        for k, v in gt_json.items():
            gt_poses[int(k)] = v
    
    # 尝试加载 BBox GT
    if os.path.exists(gt_info_path):
        print(f"✅ 加载 GT Info (BBox): {gt_info_path}")
        with open(gt_info_path, 'r') as f:
            info_json = json.load(f)
            for k, v in info_json.items():
                gt_bboxes[int(k)] = v
    else:
        print(f"⚠️ 未找到 {gt_info_path}，将无法计算包围框 IoU！")
    
    has_gt = True
else:
    print("⚠️ 未找到 scene_gt.json，仅进行纯推理。")

# --- 模型初始化 ---
input_shape = (640,640) if model_type == "yolox-s" else (960,960)
if model_type == "yolox-s":
    from exps.default.yolox_s_object_pose import Exp
elif model_type == "yolox-x":
    from exps.default.yolox_x_object_pose import Exp
else:
    raise NotImplemented

exp = Exp()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = exp.get_model()
model.to(device)
ckpt = torch.load(model_weight, map_location=device)
model.load_state_dict(ckpt["model"])
model.eval()

camK_inv = np.linalg.inv(camK)
# image_file_list = sorted([f for f in os.listdir(images_dir) if f.endswith(".png")])
image_file_list = sorted([f for f in os.listdir(images_dir) if f.endswith(".jpg")])
pbar = tqdm(image_file_list)
# --- 1. [新增] 定义误差累加列表 ---
y_axis_errors = []
z_axis_errors = []

# --- 2. [修改] 限制处理 1000 张图片 ---
max_imgs = 1000
target_file_list = image_file_list[:max_imgs] # 切片操作，取前1000张
pbar = tqdm(target_file_list)
# --- [修改] 辅助函数：计算 Z轴 角度误差 ---
def compute_z_axis_error(R_pred, R_gt):
    """
    计算两个旋转矩阵的 Z 轴 (第三列) 之间的夹角
    通常 Z 轴代表相机的朝向或物体的面朝向
    """
    # 提取 Z 轴向量 (第3列，索引为2)
    z_vec_pred = R_pred[:, 2]
    z_vec_gt = R_gt[:, 2]
    
    # 计算夹角: cos_theta = (v1 . v2) / (|v1|*|v2|)
    dot_product = np.dot(z_vec_pred, z_vec_gt)
    
    # 防止浮点数误差超出 [-1, 1]
    dot_product = np.clip(dot_product, -1.0, 1.0)
    
    angle_rad = np.arccos(dot_product)
    return np.degrees(angle_rad)

# --- [修改] 辅助函数：绘制坐标轴 (Z轴加粗高亮-蓝色) ---
def draw_axis_highlight_z(img, R, t, K, scale=30):
    points_3d = np.array([
        [0, 0, 0], [scale, 0, 0], [0, scale, 0], [0, 0, scale]
    ]).T
    points_trans = np.dot(R, points_3d) + t.reshape(3, 1)
    points_2d_hom = np.dot(K, points_trans)
    z = points_2d_hom[2, :]
    z[z==0] = 1e-5
    points_2d = (points_2d_hom[:2, :] / z).T.astype(int)
    
    origin = tuple(points_2d[0])
    # X轴(红), Y轴(绿) 细一点
    cv2.line(img, origin, tuple(points_2d[1]), (0, 0, 255), 2) 
    cv2.line(img, origin, tuple(points_2d[2]), (0, 255, 0), 2) 
    # Z轴(蓝) 加粗，OpenCV颜色为 BGR
    cv2.line(img, origin, tuple(points_2d[3]), (255, 0, 0), 5) 
    return img
# --- 辅助函数：计算 IoU ---
def compute_iou(box1, box2):
    """
    box1, box2: [x1, y1, x2, y2]
    """
    xx1 = max(box1[0], box2[0])
    yy1 = max(box1[1], box2[1])
    xx2 = min(box1[2], box2[2])
    yy2 = min(box1[3], box2[3])

    w = max(0.0, xx2 - xx1 + 1)
    h = max(0.0, yy2 - yy1 + 1)
    inter = w * h

    area1 = (box1[2] - box1[0] + 1) * (box1[3] - box1[1] + 1)
    area2 = (box2[2] - box2[0] + 1) * (box2[3] - box2[1] + 1)

    return inter / (area1 + area2 - inter)

# --- 辅助函数：计算 Y轴 角度误差 ---
def compute_y_axis_error(R_pred, R_gt):
    """
    计算两个旋转矩阵的 Y 轴 (第二列) 之间的夹角
    """
    # 提取 Y 轴向量 (第2列)
    y_vec_pred = R_pred[:, 2]
    y_vec_gt = R_gt[:, 2]
    
    # 计算夹角: cos_theta = (v1 . v2) / (|v1|*|v2|)
    # 旋转矩阵的列向量是单位向量，模长为1，所以直接点乘
    dot_product = np.dot(y_vec_pred, y_vec_gt)
    
    # 防止浮点数误差超出 [-1, 1]
    dot_product = np.clip(dot_product, -1.0, 1.0)
    
    angle_rad = np.arccos(dot_product)
    return np.degrees(angle_rad)

# --- 辅助函数：绘制坐标轴 (Y轴加粗高亮) ---
def draw_axis_highlight_y(img, R, t, K, scale=30):
    points_3d = np.array([
        [0, 0, 0], [scale, 0, 0], [0, scale, 0], [0, 0, scale]
    ]).T
    points_trans = np.dot(R, points_3d) + t.reshape(3, 1)
    points_2d_hom = np.dot(K, points_trans)
    z = points_2d_hom[2, :]
    z[z==0] = 1e-5
    points_2d = (points_2d_hom[:2, :] / z).T.astype(int)
    
    origin = tuple(points_2d[0])
    # X轴(红), Z轴(蓝) 细一点
    cv2.line(img, origin, tuple(points_2d[1]), (0, 0, 255), 2) 
    cv2.line(img, origin, tuple(points_2d[3]), (255, 0, 0), 2) 
    # Y轴(绿) 加粗，因为是重点
    cv2.line(img, origin, tuple(points_2d[2]), (0, 255, 0), 5) 
    return img

# --- 主循环 ---
for image_file in pbar:
    image_path = os.path.join(images_dir, image_file)
    try:
        image_id = int(os.path.splitext(image_file)[0])
    except ValueError:
        image_id = -1 

    origin_img = cv2.imread(image_path)
    if origin_img is None: continue
    
    padded_img, r = preprocess(origin_img, input_shape)
    img_input = torch.tensor(padded_img[None, :, :, :]).to(device)
    
    with torch.no_grad():
        output = model(img_input)
        output = postprocess_object_pose(output, 1, score_thr, 0.45)
    
    dets = output[0].detach().cpu().numpy() if output[0] is not None else []
    
    # 获取 GT 数据
    gt_R_mat = None
    gt_bbox_raw = None
    
    if has_gt and image_id in gt_poses:
        # 取第一个实例的 GT
        current_pose = gt_poses[image_id][0]
        gt_R_mat = np.array(current_pose['cam_R_m2c']).reshape(3, 3)
        gt_t_vec = np.array(current_pose['cam_t_m2c'])
        
        # 获取 BBox (如果存在) BOP格式通常是 [x, y, w, h]
        if image_id in gt_bboxes:
            gt_bbox_raw = gt_bboxes[image_id][0]['bbox_obj'] # [x, y, w, h]
            # 转换为 [x1, y1, x2, y2]
            gt_box_vis = [
                int(gt_bbox_raw[0]), int(gt_bbox_raw[1]),
                int(gt_bbox_raw[0] + gt_bbox_raw[2]), int(gt_bbox_raw[1] + gt_bbox_raw[3])
            ]
            # 绘制 GT 框 (蓝色)
            cv2.rectangle(origin_img, (gt_box_vis[0], gt_box_vis[1]), (gt_box_vis[2], gt_box_vis[3]), (255, 0, 0), 2)
            cv2.putText(origin_img, "GT Box", (gt_box_vis[0], gt_box_vis[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # 绘制 GT 轴 (仅作参考，细线)
            # draw_axis_highlight_y(origin_img, gt_R_mat, gt_t_vec, camK, scale=50)

    # 处理预测结果
    log_str = f"\nImg: {image_id} | "
    
    for inx, det in enumerate(dets):
        box, score = det[:4], det[4]
        if score > score_thr:
            # 还原坐标
            box = box / r
            x1, y1, x2, y2 = map(int, box)
            pred_box = [x1, y1, x2, y2]
            
            # 姿态解算
            r1 = det[5:8, None]
            r2 = det[8:11, None]
            r3 = np.cross(r1, r2, axis=0)
            pred_R = np.concatenate((r1, r2, r3), axis=1)

            u_scaled, v_scaled, depth_scaled = det[11], det[12], det[13]
            tz = depth_scaled * 100.0
            u_orig, v_orig = u_scaled / r, v_scaled / r
            proj_3d = np.array([u_orig, v_orig, 1.0])
            pred_t = np.matmul(camK_inv, proj_3d) * tz

            # --- 1. 绘制预测结果 (绿色) ---
            cv2.rectangle(origin_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            draw_axis_highlight_z(origin_img, pred_R, pred_t, camK, scale=5) # scale可根据物体大小调整
            
            # --- 2. 计算评价指标 ---
            metrics_txt = []
            
            # (A) 包围框 IoU
            if gt_bbox_raw is not None:
                gt_box_xyxy = [gt_bbox_raw[0], gt_bbox_raw[1], gt_bbox_raw[0]+gt_bbox_raw[2], gt_bbox_raw[1]+gt_bbox_raw[3]]
                iou = compute_iou(pred_box, gt_box_xyxy)
                metrics_txt.append(f"IoU: {iou*100:.1f}%")
                
                # 颜色指示: IoU > 0.7 绿色, 0.5-0.7 黄色, <0.5 红色
                iou_color = (0, 255, 0) if iou > 0.7 else (0, 255, 255) if iou > 0.5 else (0, 0, 255)
            else:
                iou_color = (200, 200, 200) # 灰色
                metrics_txt.append("IoU: N/A")

            # (B) [修改] Z轴对齐误差
            if gt_R_mat is not None:
                # 调用 Z 轴误差计算
                z_angle_err = compute_z_axis_error(pred_R, gt_R_mat)
                
                # --- [修改] 将当前误差加入列表 ---
                z_axis_errors.append(z_angle_err)
                # -------------------------------
                
                metrics_txt.append(f"Z-Err: {z_angle_err:.1f} deg")
                
                # 颜色指示
                ang_color = (0, 255, 0) if z_angle_err < 5.0 else (0, 255, 255) if z_angle_err < 10.0 else (0, 0, 255)
                
                # 在画面上打印误差
                label = f"IoU:{metrics_txt[0].split(': ')[1]}  Z-Err:{z_angle_err:.1f}deg"
                cv2.putText(origin_img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ang_color, 2)
                
                log_str += f"Conf: {score:.2f} | {label}"
            
            print(log_str)

    save_path = os.path.join(output_dir, f"{os.path.splitext(image_file)[0]}_eval.png")
    cv2.imwrite(save_path, origin_img)

# ... (循环结束) ...

print(f"评估完成，结果保存在: {output_dir}")
# --- [修改] 计算平均误差 (Z轴) ---
print("-" * 30)
if len(z_axis_errors) > 0:
    errors = np.array(z_axis_errors)
    mean_error = np.mean(z_axis_errors)
    std_error = np.std(z_axis_errors)
    min_error = np.min(z_axis_errors)
    max_error = np.max(z_axis_errors)
    
    # ==========================
    # 1. 绘制直方图 (Histogram)
    # ==========================
    plt.figure(figsize=(8, 6))
    plt.hist(errors, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title(f'Z-Axis Angle Error Histogram (N={len(errors)})') # 标题修改
    plt.xlabel('Z-Axis Angle Error (deg)') # 标签修改
    plt.ylabel('Count')
    plt.grid(axis='y', alpha=0.5)
    
    hist_path = os.path.join(output_dir, "eval_histogram_z.png")
    plt.savefig(hist_path)
    plt.close()

    # ==========================
    # 2. 绘制 CDF 曲线
    # ==========================
    # (此处代码逻辑无需大改，只需注意使用 errors 变量即可)
    # ...
    # 仅修改保存文件名以区分
    cdf_path = os.path.join(output_dir, "eval_cdf_z.png") 
    plt.savefig(cdf_path)
    plt.close()

    # ==========================
    # 3. 绘制箱线图
    # ==========================
    plt.figure(figsize=(6, 8))
    plt.boxplot(errors, vert=True, patch_artist=True, 
                boxprops=dict(facecolor="lightblue", color="black"), # 换个颜色区分
                medianprops=dict(color="blue", linewidth=2),
                flierprops=dict(marker='o', color='black', markersize=5))
    
    plt.title('Box Plot (Z-Axis Error)') # 标题修改
    plt.ylabel('Angle Error (deg)')
    plt.xticks([]) 

    box_path = os.path.join(output_dir, "eval_boxplot_z.png")
    plt.savefig(box_path)
    plt.close()
    
    print(f"📊 统计结果 (样本数: {len(z_axis_errors)})")
    print(f"平均 Z 轴角度误差: {mean_error:.4f}°")
    print(f"标准差: {std_error:.4f}°")
    print(f"最小/最大误差: {min_error:.2f}° / {max_error:.2f}°")
else:
    print("⚠️ 未收集到有效的误差数据")
print("-" * 30)