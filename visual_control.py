import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from mecademicpy.robot import Robot
import time
import traceback
import sys

# ==========================================
# 1. 核心数学转换函数
# ==========================================
def pose_to_matrix(pose):
    x, y, z, alpha, beta, gamma = pose
    rot = R.from_euler('XYZ', [alpha, beta, gamma], degrees=True)
    matrix = np.eye(4)
    matrix[:3, :3] = rot.as_matrix()
    matrix[:3, 3] = [x, y, z]
    return matrix

def matrix_to_pose(matrix):
    x, y, z = matrix[:3, 3]
    rot = R.from_matrix(matrix[:3, :3])
    alpha, beta, gamma = rot.as_euler('XYZ', degrees=True)
    return [x, y, z, alpha, beta, gamma]

# ==========================================
# 2. 标定与硬件参数
# ==========================================
# 斜的
# CAMERA_MATRIX = np.array([
#     [626.166019129910,   0.0,              283.271956088453],
#     [0.0,               625.644158156071,  272.599191565349],
#     [0.0,               0.0,               1.0]
# ], dtype=np.float64)
# #
CAMERA_MATRIX = np.array([
    [625.310436676706, 0.0, 302.951560490233],
    [0.0, 625.939956229372, 254.396214297538],
    [0.0, 0.0, 1.0]
], dtype=np.float64)
# DIST_COEFFS = np.array([-0.180105070665943,	0.387495691062819, 0, 0, 0], dtype=np.float64)
DIST_COEFFS = np.array([-0.240801707427743,	0.952137157060261, 0, 0, 0], dtype=np.float64)
# 更新后的手眼标定矩阵 (T_EndEffector_to_Camera)斜的
# T_Camera_Flange = np.array([
#     [-0.9819,  0.1888,  0.0123,  -0.4497],
#     [-0.1886, -0.9819,  0.0197, -31.9137],
#     [ 0.0158,  0.0170,  0.9997,  23.7627],
#     [ 0.0000,  0.0000,  0.0000,   1.0000]
# ])
T_Camera_Flange = np.array([
    [-0.0130,  0.9994,  0.0307,  -0.5493],
    [-0.9660, -0.0204,  0.2579, -20.7097],
    [ 0.2583, -0.0263,  0.9657,  24.9642],
    [ 0.0000,  0.0000,  0.0000,   1.0000]
])

T_Tool_Flange = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 55],
    [0, 0, 0, 1]
])

PATTERN_SIZE = (11, 8)
SQUARE_SIZE = 1.5

# 🌟 固定的拍照关节姿态 (Joint 1 到 Joint 6，单位：度)
HOME_JOINTS = [0.000436, 21.917291, 34.022573, -0.004159, 34.192809, -0.00385]

# ==========================================
# 3. 视觉识别逻辑
# ==========================================
def get_board_pose(frame):
    print("  -> [Debug] 进入 get_board_pose 函数...", flush=True)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 升级：使用精度更高的 SB 算法
    ret, corners = cv2.findChessboardCornersSB(gray, PATTERN_SIZE, cv2.CALIB_CB_ACCURACY)

    if ret:
        print("  -> [Debug] ✅ 成功找到角点！正在解算 PnP 并绘制坐标轴...", flush=True)

        # 准备物理坐标点
        objp = np.zeros((PATTERN_SIZE[0] * PATTERN_SIZE[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:PATTERN_SIZE[0], 0:PATTERN_SIZE[1]].T.reshape(-1, 2)
        objp *= SQUARE_SIZE

        # PnP 解算获取旋转向量 rvec 和平移向量 tvec
        valid, rvec, tvec = cv2.solvePnP(objp, corners, CAMERA_MATRIX, DIST_COEFFS)

        if valid:
            axis_length = 5.0
            debug_img = frame.copy()

            # 画出 X(红) Y(绿) Z(蓝) 三轴
            cv2.drawFrameAxes(debug_img, CAMERA_MATRIX, DIST_COEFFS, rvec, tvec, axis_length)

            # 在原点位置画一个显眼的黄点
            origin_pixel, _ = cv2.projectPoints(np.array([(0.0, 0.0, 0.0)]), rvec, tvec, CAMERA_MATRIX, DIST_COEFFS)
            center = tuple(origin_pixel[0][0].astype(int))
            cv2.circle(debug_img, center, 5, (0, 255, 255), -1)

            cv2.imwrite("debug_origin_axes.jpg", debug_img)
            print(f"  -> [Debug] 坐标轴已绘制并保存至 debug_origin_axes.jpg", flush=True)

            rot_mat, _ = cv2.Rodrigues(rvec)
            T_Board_Camera = np.eye(4)
            T_Board_Camera[:3, :3] = rot_mat
            T_Board_Camera[:3, 3] = tvec.flatten()
            return T_Board_Camera

    print("  -> [Debug] ❌ 识别失败。", flush=True)
    return None

# ==========================================
# 4. 主程序流程
# ==========================================
def main():
    print("[Debug] 程序启动...", flush=True)
    robot = Robot()
    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640) 
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("❌ [Debug] 严重错误：无法打开相机索引 0！请检查 USB 连接或更改索引。", flush=True)
        return

    try:
        print("正在连接机械臂并初始化...", flush=True)
        robot.Connect(address='192.168.0.100')

        robot.SetWorkZoneLimits(40, -200, 45, 300, 200, 400)
        robot.SetWorkZoneCfg(4, 1)
        print("✅ 硬件已就绪，安全空间已更新（Z_min=60）。", flush=True)

        robot.ActivateRobot()
        robot.Home()
        robot.WaitHomed()

        print(f"🚀 正在移动到固定拍照姿态: {HOME_JOINTS}...", flush=True)
        robot.SetJointVel(10)
        robot.MoveJoints(*HOME_JOINTS)
        robot.WaitIdle()
        print("✅ 已到达拍照位置。", flush=True)

        print("📷 正在打开相机画面，请在弹出的窗口中按【空格键】进行拍照 (按 ESC 退出)...", flush=True)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ [Debug] cap.read() 失败，无法读取视频流！", flush=True)
                break

            display_frame = frame.copy()
            cv2.putText(display_frame, "Press SPACE to Capture | ESC to Quit", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Live Camera", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                print("📸 已按空格键！正在记录机械臂位姿...", flush=True)
                current_pose = robot.GetPose()
                print(f"  -> [Debug] 当前拍照法兰位姿: {current_pose}", flush=True)
                T_Flange_Base_Snap = pose_to_matrix(current_pose)
                cv2.imwrite("debug_raw_capture.jpg", frame)
                break
            elif key == 27:
                print("🚪 用户按下了 ESC 键，程序主动退出。", flush=True)
                return

        cv2.destroyWindow("Live Camera")

        print("\n================== 图像分析阶段 ==================", flush=True)
        T_Board_Camera = get_board_pose(frame)

        if T_Board_Camera is None:
            print("\n❌ 严重错误：视觉识别算法未通过！程序即将终止。", flush=True)
            return

        print("\n================== 坐标计算阶段 ==================", flush=True)
        T_Board_Base = T_Flange_Base_Snap @ T_Camera_Flange @ T_Board_Camera

        T_Offset = np.eye(4)
        T_Offset[2, 3] = -0.5
        print(f"  -> [Debug] 采用的偏移策略: Z轴拔高 20mm (对准原点角点)", flush=True)

        T_Target_Base = T_Board_Base @ T_Offset
        T_Flange_Target = T_Target_Base @ np.linalg.inv(T_Tool_Flange)

        target_pose = matrix_to_pose(T_Flange_Target)
        print(target_pose)
        print(f"  -> [Debug] 最终计算出的原始目标位姿: {target_pose}", flush=True)

        print("\n================== 移动安全校验 ==================", flush=True)
        target_z = target_pose[2]
        if target_z < 60:
            print(f"❌ 触发防撞拦截！计算出的目标高度 Z={target_z:.2f} 小于安全阈值(60)！", flush=True)
            return

        print(f"🎯 校验通过！目标法兰位姿: {[round(v, 2) for v in target_pose]}", flush=True)

        input("\n⚠️ 请确认周围安全，按【回车键】开始移动至标定板上方 20mm...")

        # target_pose[3] = 179.998
        # target_pose[4] = -0.133
        target_pose[5] = 179.992

        robot.SetCartLinVel(10)
        robot.MovePose(*target_pose)
        robot.WaitIdle()
        print("✅ 移动任务圆满完成。", flush=True)

        # ==========================================
        # 🌟 核心修改：保持上电，弹窗等待 ESC
        # ==========================================
        print("\n================== 任务结束 ==================", flush=True)
        print("🛑 机械臂已到达目标位置并保持锁定（处于上电状态）。", flush=True)
        print("👉 请在弹出的控制窗口中按【ESC】键安全下电并退出...", flush=True)

        # 生成一个简单的黑色状态窗口，提示用户按键
        status_img = np.zeros((150, 500, 3), dtype=np.uint8)
        cv2.putText(status_img, "Robot is holding position.", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(status_img, "Press ESC to Power Off", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Power Control", status_img)

        # 死循环检测按键，直到按下 ESC
        while True:
            if cv2.waitKey(100) & 0xFF == 27:  # 27 对应键盘上的 ESC 键
                print("🚪 接收到 ESC 指令，开始执行下电流程...", flush=True)
                break

    except Exception as e:
        print(f"\n❌ [Debug] 发生未捕获的异常: {e}", flush=True)
        print("--- 详细报错堆栈 ---", flush=True)
        traceback.print_exc()
        print("--------------------", flush=True)

    finally:
        # 当上面的 while 循环被 break 后，程序会自动跳到这里执行下电
        print("\n[Debug] 进入清理和安全断开流程...", flush=True)
        if 'robot' in locals() and robot is not None:
            try:
                robot.DeactivateRobot()
                robot.Disconnect()
                print("  -> [Debug] 机械臂已断开。", flush=True)
            except Exception as e:
                print(f"  -> [Debug] 断开机械臂时发生小错误(可忽略): {e}", flush=True)

        if 'cap' in locals() and cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("🔌 系统已安全关闭。", flush=True)


if __name__ == "__main__":
    main()