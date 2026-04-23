import os
import json
import cv2
import torch
from tqdm import tqdm

# 从 YOLOX 导入必要的数据预处理和后处理模块
from yolox.data.data_augment import preproc as preprocess
from yolox.utils import postprocess_object_pose

# -------------- 配置区域 --------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
model_type = "yolox-x" 
model_weight = os.path.join(ROOT_DIR, "./YOLOX_outputs/yolox_x_object_pose/best_ckpt.pth")

# 待标注的真实图片文件夹路径
images_dir = os.path.join(ROOT_DIR, "images_labels", "rgb2") 
# 生成的 JSON 标注文件保存路径
output_json_dir = os.path.join(ROOT_DIR, "images_labels", "label2") 

# 置信度阈值 (建议设置高一些，例如 0.5-0.6，这样只有 AI 非常确定的目标才会生成标注，减少人工删框的工作量)
score_thr = 0.7
# ------------------------------------------

os.makedirs(output_json_dir, exist_ok=True)

# --- 1. 模型初始化 ---
input_shape = (640, 640) if model_type == "yolox-s" else (960, 960)
if model_type == "yolox-s":
    from exps.default.yolox_s_object_pose import Exp
elif model_type == "yolox-x":
    from exps.default.yolox_x_object_pose import Exp
else:
    raise NotImplementedError

exp = Exp()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = exp.get_model()
model.to(device)
ckpt = torch.load(model_weight, map_location=device)
model.load_state_dict(ckpt["model"])
model.eval()

# --- 2. 获取图片列表 ---
image_file_list = sorted([f for f in os.listdir(images_dir) if f.endswith((".jpg", ".png", ".jpeg"))])
pbar = tqdm(image_file_list, desc="AI Auto-Labeling")

# --- 3. 主推理循环 ---
for image_file in pbar:
    image_path = os.path.join(images_dir, image_file)
    origin_img = cv2.imread(image_path)
    
    if origin_img is None: 
        print(f"⚠️ 无法读取图片，已跳过: {image_file}")
        continue
    
    # 获取图片的原始宽高，用于写入 JSON
    height, width = origin_img.shape[:2]
    
    # 预处理与推理
    padded_img, r = preprocess(origin_img, input_shape)
    img_input = torch.tensor(padded_img[None, :, :, :]).to(device)
    
    with torch.no_grad():
        output = model(img_input)
        output = postprocess_object_pose(output, 1, score_thr, 0.45)
    
    dets = output[0].detach().cpu().numpy() if output[0] is not None else []
    
    valid_shapes = []
    
    # 解析检测结果
    for det in dets:
        box, score = det[:4], det[4]
        if score > score_thr:
            # 还原坐标到原图尺度
            box = box / r
            x1, y1, x2, y2 = map(float, box) # 标注软件支持浮点数，保留精度
            
            # 按照你提供的样例格式，严格构建 4 个顶点的 rectangle
            # 顺序: 左上, 右上, 右下, 左下
            points = [
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2]
            ]
            
            # 构建单个 object 的 shape 字典
            shape = {
                "label": "1",          # 默认标签名，按照你的样例设为 "1"
                "score": float(score), # 记录置信度（有些 LabelMe 版本支持显示）
                "points": points,
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {},
                "kie_linking": []
            }
            valid_shapes.append(shape)
    
    # --- 4. 关键逻辑：若 AI 未识别出任何物体，直接跳过，不生成 JSON ---
    if len(valid_shapes) == 0:
        continue
        
    # --- 5. 构建完整 JSON 并保存 ---
    json_data = {
        "version": "3.3.4",
        "flags": {},
        "shapes": valid_shapes,
        "imagePath": image_file,  # 确保这里和原图文件名一致
        "imageData": None,        # 设为 None，LabelMe 会自动去同级目录找对应的 imagePath 图片
        "imageHeight": height,
        "imageWidth": width
    }
    
    # 构造输出文件名 (例如: 000901.jpg -> 000901.json)
    json_filename = os.path.splitext(image_file)[0] + ".json"
    json_path = os.path.join(output_json_dir, json_filename)
    
    with open(json_path, 'w', encoding='utf-8') as f:
        # indent=2 使生成的 JSON 格式排版美观，和样例一致
        json.dump(json_data, f, ensure_ascii=False, indent=2)

print(f"\n✅ 自动标注已全部完成！生成的 JSON 文件存放在: {os.path.abspath(output_json_dir)}")