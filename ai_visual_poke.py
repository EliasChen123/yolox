import cv2
import torch
import numpy as np
import time
import traceback
from scipy.spatial.transform import Rotation as R
from mecademicpy.robot import Robot

# 确保 yolox 及其依赖在你的 Python 路径中
from yolox.data.data_augment import preproc as preprocess
from yolox.utils import postprocess_object_pose

# ==========================================
# 1. 标定参数 (严格使用 visual_control.py 的值)
# ==========================================

# 斜的
# CAMERA_MATRIX = np.array([
#     [625.310436676706, 0.0, 302.951560490233],
#     [0.0, 625.939956229372, 254.396214297538],
#     [0.0, 0.0, 1.0]
# ], dtype=np.float64)

# 正的
CAMERA_MATRIX = np.array([
    [626.166019129910,   0.0,              283.271956088453],
    [0.0,               625.644158156071,  272.599191565349],
    [0.0,               0.0,               1.0]
], dtype=np.float64)

#斜的
# DIST_COEFFS = np.array([-0.240801707427743, 0.952137157060261, 0, 0, 0], dtype=np.float64)

#正的
DIST_COEFFS = np.array([-0.180105070665943,	0.387495691062819, 0, 0, 0], dtype=np.float64)

CAM_K_INV = np.linalg.inv(CAMERA_MATRIX)

# 手眼标定：相机相对于法兰的位姿
#斜的
# T_Camera_Flange = np.array([
#     [-0.0130, 0.9994, 0.0307, -0.5493],
#     [-0.9660, -0.0204, 0.2579, -20.7097],
#     [0.2583, -0.0263, 0.9657, 24.9642],
#     [0.0000, 0.0000, 0.0000, 1.0000]
# ])

#正的
T_Camera_Flange = np.array([
    [-0.9819,  0.1888,  0.0123,  -0.4497],
    [-0.1886, -0.9819,  0.0197, -31.9137],
    [ 0.0158,  0.0170,  0.9997,  23.7627],
    [ 0.0000,  0.0000,  0.0000,   1.0000]
])

# 工具偏移：TCP 相对于法兰的偏移
T_Tool_Flange = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 55], [0, 0, 0, 1]])

# 拍照位关节姿态
HOME_JOINTS = [0.002586, 18.055173, 31.003292, -0.013673, 41.257569, -0.002981]

# YOLOX 模型配置
MODEL_TYPE = "yolox-x"
MODEL_WEIGHT = "./YOLOX_outputs/yolox_x_object_pose/best_ckpt.pth"
SCORE_THR = 0.8
INPUT_SHAPE = (960, 960)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. 辅助函数：姿态计算与绘图
# ==========================================
def init_yolox_model():
    from exps.default.yolox_x_object_pose import Exp
    exp = Exp()
    model = exp.get_model().to(DEVICE)
    model.eval()
    ckpt = torch.load(MODEL_WEIGHT, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    return model


def pose_to_matrix(pose):
    rot = R.from_euler('XYZ', pose[3:], degrees=True)
    matrix = np.eye(4)
    matrix[:3, :3] = rot.as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def matrix_to_pose(matrix):
    x, y, z = matrix[:3, 3]
    rot = R.from_matrix(matrix[:3, :3])
    alpha, beta, gamma = rot.as_euler('XYZ', degrees=True)
    return [x, y, z, alpha, beta, gamma]


def draw_axis_highlight_z(img, R_mat, t_vec, scale=15):
    """绘制 3D 坐标轴：X-红, Y-绿, Z-蓝粗"""
    points_3d = np.array([[0, 0, 0], [scale, 0, 0], [0, scale, 0], [0, 0, scale]]).T
    points_trans = np.dot(R_mat, points_3d) + t_vec.reshape(3, 1)
    points_2d_hom = np.dot(CAMERA_MATRIX, points_trans)
    z = points_2d_hom[2, :]
    z[z == 0] = 1e-5
    points_2d = (points_2d_hom[:2, :] / z).T.astype(int)

    origin = tuple(points_2d[0])
    cv2.line(img, origin, tuple(points_2d[1]), (0, 0, 255), 2)  # X
    cv2.line(img, origin, tuple(points_2d[2]), (0, 255, 0), 2)  # Y
    cv2.line(img, origin, tuple(points_2d[3]), (255, 0, 0), 5)  # Z (高亮)
    return img


def process_frame(frame, model):
    """推理并返回渲染后的图像和转换矩阵"""
    vis_img = frame.copy()
    padded_img, r = preprocess(frame, INPUT_SHAPE)
    img_input = torch.tensor(padded_img[None, :, :, :]).to(DEVICE)

    with torch.no_grad():
        output = model(img_input)
        output = postprocess_object_pose(output, 1, SCORE_THR, 0.45)

    if output[0] is None:
        return vis_img, None

    # 获取最高分目标
    dets = output[0].detach().cpu().numpy()
    best_det = dets[np.argmax(dets[:, 4])]

    # 解析框和分数
    box, score = best_det[:4] / r, best_det[4]
    x1, y1, x2, y2 = map(int, box)

    # 1. 提取旋转 R
    r1, r2 = best_det[5:8, None], best_det[8:11, None]
    r3 = np.cross(r1, r2, axis=0)
    rotation_mat = np.concatenate((r1, r2, r3), axis=1)

    # 2. 提取平移 t
    tz = best_det[13] * 100.0  # 深度还原 (mm)
    u_orig, v_orig = best_det[11] / r, best_det[12] / r
    pred_t = np.matmul(CAM_K_INV, np.array([u_orig, v_orig, 1.0])) * tz

    # 3. 绘图渲染 (可视化功能回归)
    cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    vis_img = draw_axis_highlight_z(vis_img, rotation_mat, pred_t)
    info = f"Score:{score:.2f} Z:{pred_t[2]:.1f}mm"
    cv2.putText(vis_img, info, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    T_Card_Cam = np.eye(4)
    T_Card_Cam[:3, :3], T_Card_Cam[:3, 3] = rotation_mat, pred_t.flatten()
    return vis_img, T_Card_Cam


# ==========================================
# 3. 主程序控制流
# ==========================================
def main():
    model = init_yolox_model()
    robot = Robot()
    cap = cv2.VideoCapture(0)

    try:
        print("🔌 正在连接机械臂...")
        robot.Connect(address='192.168.0.100')
        robot.ActivateRobot()
        robot.Home()
        robot.WaitHomed()

        # 移动到拍照位
        robot.SetJointVel(15)
        robot.MoveJoints(*HOME_JOINTS)
        robot.WaitIdle()

        print("\n📷 实时预览中... 请确认 AI 识别轴稳定。")
        print("👉 按【空格键】锁定目标并移动 | 按【ESC】退出")

        T_Card_Cam_Final = None
        T_Flange_Snap = None

        while True:
            ret, frame = cap.read()
            if not ret: break

            # 实时跑推理并显示可视化效果
            vis, T_mat = process_frame(frame, model)

            cv2.imshow("AI Real-time Preview", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                if T_mat is not None:
                    T_Flange_Snap = pose_to_matrix(robot.GetPose())
                    T_Card_Cam_Final = T_mat
                    print("✅ 目标已锁定！")
                    break
                else:
                    print("⚠️ 未检测到目标，请调整位置。")
            elif key == 27:
                return

        cv2.destroyWindow("AI Real-time Preview")

        # ================= 坐标计算 =================
        # 基座下的卡片位姿
        T_Card_Base = T_Flange_Snap @ T_Camera_Flange @ T_Card_Cam_Final

        # 设定最终停止的偏移（例如在卡片上方 20mm）
        T_Offset = np.eye(4)
        T_Offset[2, 3] = -5.0  # 如果机械臂方向相反，请尝试改为 20.0

        T_Target_Base = T_Card_Base @ T_Offset
        T_Flange_Target = T_Target_Base @ np.linalg.inv(T_Tool_Flange)

        target_pose = matrix_to_pose(T_Flange_Target)
        # 148.793823, -0.0043, 127.608994, 179.990969, -0.316033, 179.984105
        target_pose[5] = 179.992  # 锁定末端旋转

        # 安全高度检查
        if target_pose[2] < 60:
            print(f"❌ 触发防撞：计算高度 Z={target_pose[2]:.1f} 过低。")
            return

        input(f"\n🎯 目标点已就绪: {[round(x, 1) for x in target_pose[:3]]}。确认周围安全，按【回车】移动...")

        # ================= 执行单次移动 =================
        robot.SetCartLinVel(20)
        robot.MovePose(*target_pose)
        robot.WaitIdle()
        print("🏁 已到达目标位置。")

        # 保持姿态，等待手动退出
        print("👉 按下状态窗口上的 [ESC] 键安全下电。")
        status_img = np.zeros((100, 400, 3), dtype=np.uint8)
        cv2.putText(status_img, "Reached! Press ESC to Quit", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Control Center", status_img)
        while True:
            if cv2.waitKey(100) & 0xFF == 27: break

    except Exception as e:
        traceback.print_exc()
    finally:
        if 'robot' in locals():
            robot.DeactivateRobot()
            robot.Disconnect()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()