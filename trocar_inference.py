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
import os
from tqdm import tqdm
import cv2
import numpy as np
import torch
from yolox.data.data_augment import preproc as preprocess
from yolox.utils import postprocess_object_pose
# -------------- 需要填写内容 --------------
# 推理config
model_type = "yolox-s" # 输入yolox-s或者yolox-x两种之一
model_weight = "./YOLOX_outputs/yolox_s_object_pose/last_epoch_ckpt.pth"
images_dir = "./datasets/demo_images/"
score_thr = 0.9 # 得分过滤
camK = np.array([[5333.333333333333, 0.0, 959.5],
                 [0.0, 5333.333333333333, 539.5],
                 [0.0, 0.0, 1.0]])
# ------------------------------------------

input_shape = (640,640) if model_type == "yolox-s" else (960,960)
if model_type == "yolox-s":
    from exps.default.yolox_s_object_pose import Exp
elif model_type == "yolox-x":
    from exps.default.yolox_x_object_pose import Exp
else:
    raise NotImplemented
image_file_list = sorted(os.listdir(images_dir))
pbar = tqdm(enumerate(image_file_list), total=len(image_file_list))
exp = Exp()
device = torch.device("cuda")
model = exp.get_model()
model.to(device)
ckpt = torch.load(model_weight, map_location=device)
# resume the model state dict
model.load_state_dict(ckpt["model"])
model.eval()

# 求相机内参逆，从像素平面转到3d
camK_inv = np.linalg.inv(camK)

for img_index, image_file in pbar:
    if image_file.endswith("png"):
        image_path = os.path.join(images_dir, image_file)
        origin_img = cv2.imread(image_path)
        padded_img, r = preprocess(origin_img, input_shape)
        img_input = torch.tensor(padded_img[None, :, :, :]).to(device)
        output = model(img_input)
        # (x1, y1, x2, y2, obj_conf, R, T, class_conf, class_pred)
        output = postprocess_object_pose(output, 1, score_thr, 0.45)
        dets = output[0].detach().cpu().numpy()

        print("#-------------------------------")
        print("图像", image_path, "推理结果如下：")
        for inx, det in enumerate(dets):
            box, score, cls = det[:4], det[4], int(det[-1])
            if score>score_thr:
                box = box / r
                """
                    在数据预处理时，对偏移量进行过如下操作： ---来自于yolox根目录/yolox/data/datasets/trocar.py
                    偏移量T变换步骤：
                        1.将三维偏移向量 T 做透视归一化：T/T[2]
                        2.左乘相机内参矩阵 camK 得到像素坐标（取前两位）
                        3.用缩放因子 r 对像素坐标做缩放
                        4.深度值 T[2] 被除以 100 后存储
                    计算图像缩放尺度
                    r = min(self.img_size[0] / height, self.img_size[1] / width)
                        
                    obj_centre_2d = np.matmul(self.camera_matrix.reshape(3,3), np.array(obj["T"])/obj["T"][2])[:2]  #rotation vec not required for the center point
                    obj_centre_2d = np.squeeze(obj_centre_2d)
                    res[ix, -3:-1] = obj_centre_2d
                    res[ix, -1] = obj["T"][2] / 100.0
                    res[:, -3:-1] *= r

                    旋转矩阵R变换步骤：
                        1.取3x3旋转矩阵的前2列
                        2.展平成1x6向量后存储
                    R_gs = np.array(obj["R"]).reshape(3,3)
                    obj["R_gs"] = np.squeeze(R_gs[:, :2].transpose().reshape(6, 1))
                    res[ix, -9:-3] = obj["R_gs"]

                    注意：下面的过程就是将上述步骤进行逆变换得到原始的数据维度
                """
                # 旋转矩阵处理
                r1 = det[5:8, None]
                r2 = det[8:11, None]
                r3 = np.cross(r1, r2, axis=0)
                rotation_mat = np.concatenate((r1, r2, r3), axis=1)
                # 单独处理偏移量
                u_scaled = det[11]
                v_scaled = det[12]
                depth_scaled = det[13]

                u_original_proj = u_scaled / r # 像素平面上的中心点坐标u
                v_original_proj = v_scaled / r # 像素平面上的中心点坐标v

                # 还原深度值
                tz = depth_scaled * 100.0
                # 构造齐次投影[u,v,1]
                proj_3d = np.array([u_original_proj, v_original_proj, 1.0])
                # 从u,v得到3d向量
                T_normalized = np.matmul(camK_inv, proj_3d)
                original_T = T_normalized * tz

                # 画图
                # 确保框坐标为整数（像素坐标必须是整数）
                x1, y1, x2, y2 = map(int, box)

                # 绘制矩形框：参数为 图像、左上角、右下角、颜色、线条粗细
                cv2.rectangle(origin_img, (x1, y1), (x2, y2), (0,255,0), 2)
                # 绘制物体中心点
                u, v = map(int, (u_original_proj, v_original_proj))
                cv2.circle(origin_img, (u, v), 5, (0,0,255), -1)
                cv2.putText(origin_img, f"({u},{v})", (u+10, v-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

                print(f"第{inx+1}结果")
                print("预测像素坐标框：")
                print(box)
                print("置信度得分：", score)
                print("旋转矩阵：")
                print(rotation_mat)
                print("偏移量：")
                print(f"tx:{original_T[0]}, ty:{original_T[1]}, tz:{original_T[2]}")
                print("#-------------------------------")
        cv2.imwrite(image_path.replace(".png", "-view.png"), origin_img)

