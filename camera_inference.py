import cv2
import torch
import numpy as np
import os
import time
# 确保 yolox 在你的 python path 中，或者该脚本在 yolox 根目录下运行
from yolox.data.data_augment import preproc as preprocess
from yolox.utils import postprocess_object_pose

# ================= 配置区域 =================
# 模型配置
model_type = "yolox-x" 
# model_weight = "./YOLOX_outputs/yolox_s_object_pose/last_epoch_ckpt.pth"
model_weight = "./YOLOX_outputs/yolox_x_object_pose/best_ckpt.pth"

# [修改] 根据 inference_eval 逻辑，YOLOX-X 使用 960x960 以获得最佳精度
if model_type == "yolox-s":
    input_shape = (640, 640)
    from exps.default.yolox_s_object_pose import Exp
elif model_type == "yolox-x":
    input_shape = (960, 960)
    from exps.default.yolox_x_object_pose import Exp
else:
    raise NotImplementedError("Model type not supported")

score_thr = 0.7
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 相机内参 (保持您真实摄像头的标定数据)

# camK = np.array([[393.37493896484375, 0, 316.4647216796875],
#               [0, 392.41796875, 235.78736877441406],
#               [0,  0,  1]])

camK = np.array([
    [626.166019129910,   0.0,              283.271956088453],
    [0.0,               625.644158156071,  272.599191565349],
    [0.0,               0.0,               1.0]
], dtype=np.float64)

DIST_COEFFS = np.array([-0.180105070665943,	0.387495691062819, 0, 0, 0], dtype=np.float64)
camK_inv = np.linalg.inv(camK)

# ===========================================

def init_model():
    """初始化 YOLOX 模型"""
    print(f"⏳ 正在加载 YOLOX 模型 ({model_type}): {model_weight} ...")
    print(f"   输入分辨率: {input_shape}")
    exp = Exp()
    model = exp.get_model()
    model.to(device)
    model.eval()
    
    ckpt = torch.load(model_weight, map_location=device)
    model.load_state_dict(ckpt["model"])
    print("✅ 模型加载完成")
    return model

def draw_axis_highlight_z(img, R, t, K, scale=50):
    """
    [修改] 移植自 inference_eval 的可视化风格：Z轴(蓝色)加粗高亮
    """
    points_3d = np.array([
        [0, 0, 0], [scale, 0, 0], [0, scale, 0], [0, 0, scale]
    ]).T
    points_trans = np.dot(R, points_3d) + t.reshape(3, 1)
    points_2d_hom = np.dot(K, points_trans)
    z = points_2d_hom[2, :]
    z[z==0] = 1e-5
    points_2d = (points_2d_hom[:2, :] / z).T.astype(int)
    
    # --- 原始脚本的防暴走检查 (保留以防止实时检测时崩溃) ---
    h, w = img.shape[:2]
    if np.any(points_2d < -w) or np.any(points_2d > 2*w) or \
       np.any(points_2d < -h) or np.any(points_2d > 2*h):
        return img 
    # -----------------------------------------------

    origin = tuple(points_2d[0])
    
    # X轴 (红) - 细
    cv2.line(img, origin, tuple(points_2d[1]), (0, 0, 255), 2) 
    # Y轴 (绿) - 细
    cv2.line(img, origin, tuple(points_2d[2]), (0, 255, 0), 2) 
    # Z轴 (蓝) - 粗 (Highlight)
    cv2.line(img, origin, tuple(points_2d[3]), (255, 0, 0), 5) 
    
    return img

def process_frame(frame, model,camK,camK_inv):
    """
    单帧处理
    """
    vis_img = frame.copy()
    
    # 1. 预处理
    padded_img, r = preprocess(frame, input_shape)
    img_input = torch.tensor(padded_img[None, :, :, :]).to(device)

    # 2. 推理
    with torch.no_grad():
        output = model(img_input)
        output = postprocess_object_pose(output, 1, score_thr, 0.45)

    if output[0] is None:
        return vis_img

    dets = output[0].detach().cpu().numpy()

    # 3. 解析与绘制
    for det in dets:
        box, score = det[:4], det[4]
        if score > score_thr:
            # 还原框坐标
            box = box / r
            x1, y1, x2, y2 = map(int, box)

            # --- 姿态还原 ---
            r1 = det[5:8, None]
            r2 = det[8:11, None]
            r3 = np.cross(r1, r2, axis=0)
            rotation_mat = np.concatenate((r1, r2, r3), axis=1)

            u_scaled, v_scaled, depth_scaled = det[11], det[12], det[13]
            
            # 还原坐标
            u_original = u_scaled / r 
            v_original = v_scaled / r
            
            # 深度值
            tz = depth_scaled * 100.0 
            
            # 反投影计算 Translation
            proj_3d = np.array([u_original, v_original, 1.0])
            T_normalized = np.matmul(camK_inv, proj_3d)
            pred_t = T_normalized * tz 

            # --- 绘图 ---
            # 1. 画框 (绿色)
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 2. 画轴 (使用高亮 Z 轴的新函数)
            vis_img = draw_axis_highlight_z(vis_img, rotation_mat, pred_t, camK, scale=10)

            # 3. 信息文字
            info = f"Score:{score:.2f} Z:{pred_t[2]:.1f}mm"
            cv2.putText(vis_img, info, (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return vis_img


def main():
    try:
        model = init_model()
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 初始化相机
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640) 
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # 1. 获取相机的真实分辨率
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 2. 动态生成近似内参 (Blind Guess)
    # 经验值：对于大多数笔记本自带或USB摄像头，焦距约为宽度的 0.8 倍
    f_guess = W * 0.8 

    # camK = np.array([
    #     [f_guess, 0,       W / 2.0],
    #     [0,       f_guess, H / 2.0],
    #     [0,       0,       1.0]
    # ])
    camK_inv = np.linalg.inv(camK)
    
    if not cap.isOpened():
        print("❌ 无法打开摄像头，请尝试更改 ID")
        return
    
    fps_cam = cap.get(cv2.CAP_PROP_FPS)
    if fps_cam <= 0: fps_cam = 30.0

    print("🚀 实时推理开始 (Z轴高亮模式)...")
    print("   [q]     退出")
    print("   [SPACE] 开始/停止 录制")

    DISPLAY_SCALE = 0.5
    video_dir = "./video"
    os.makedirs(video_dir, exist_ok=True)
    is_recording = False
    video_writer = None

    while True:
        ret, frame = cap.read()
        if not ret: break

        t0 = time.time()
        
        # 1. 推理
        vis_frame = process_frame(frame, model, camK, camK_inv)
        
        # 录制
        if is_recording and video_writer is not None:
            video_writer.write(vis_frame)

        current_fps = 1 / (time.time() - t0 + 1e-6)

        # 2. 显示
        h, w = vis_frame.shape[:2]
        new_dim = (int(w * DISPLAY_SCALE), int(h * DISPLAY_SCALE))
        show_frame = cv2.resize(vis_frame, new_dim)

        cv2.putText(show_frame, f"FPS: {current_fps:.1f}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if is_recording:
            cv2.circle(show_frame, (new_dim[0] - 30, 30), 10, (0, 0, 255), -1)
            cv2.putText(show_frame, "REC", (new_dim[0] - 80, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("YOLOX Pose Inference (Z-Highlight)", show_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == 32: # SPACE
            if not is_recording:
                # 开始录制
                files = os.listdir(video_dir)
                max_idx = -1
                for f in files:
                    if f.endswith(".mp4"):
                        try:
                            idx = int(os.path.splitext(f)[0])
                            if idx > max_idx: max_idx = idx
                        except ValueError: pass
                
                next_name = f"{max_idx + 1}.mp4"
                save_path = os.path.join(video_dir, next_name)
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
                video_writer = cv2.VideoWriter(save_path, fourcc, fps_cam, (w, h))
                is_recording = True
                print(f"🎥 开始录制: {save_path}")
            else:
                # 停止录制
                is_recording = False
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
                print("⏹️  停止录制")

    if video_writer is not None:
        video_writer.release()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()