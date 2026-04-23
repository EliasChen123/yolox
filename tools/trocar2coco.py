# 自定义数据集转pose coco训练格式
# ------------------ 数据存储格式 ------------------
"""
bop_dataset
    |
    train_pbr
        |
        000000
            |
            |----rgb
                |----000000.png
                |----000001.png
            |----mask
                |----000000_000000.png
                |----000001_000000.png
            |----depth
                |----000000.png
                |----000001.png
            |----scene_camera.json  # 相机内参cam_K
            |----scene_gt.json      # 物体到相机旋转矩阵cam_R_m2c, 物体到相机偏移向量cam_t_m2c
            |----scene_gt_coco.json # 用不到
            |----scene_gt_info.json # 物体在画面中的坐标框bbox_obj
    |
    val_pbr
        |
        ...
"""

import os
from tqdm import tqdm
import json
import cv2

class_to_name = {
    0: "trocar"
}

def convert_trocar2coco(split='train', type='real', datapath="./datasets/bop_dataset"):
    basepath = os.path.join(datapath, "train_pbr" if split=="train" else "val_pbr")
    outfile = os.path.join(datapath, 'instances_{}_{}.json'.format(split, type))
    data_folders = sorted(os.listdir(basepath))

    for data_folder_idx, data_folder in enumerate(data_folders):
        data_path = os.path.join(basepath, data_folder) 
        annotations_gt = dict()
         # 在bop test中scene_camera.json是相机内参文件
        for f in ('scene_gt_info.json', 'scene_gt.json', 'scene_camera.json'):
            path = os.path.join(data_path,  f)
            if os.path.exists(path): 
                print("Loading {}".format(path))
                with open(path) as foo:
                    annotations_gt[f.split('.')[0]] = json.load(foo)
        # 相机内参的json文件需要表示为：
        # camera_matrix[camera_name.split(".")[0]] = \
        #       np.array([camera_params['fx'], 0, camera_params['cx'], 0.0, camera_params['fy'], camera_params['cy'], 0.0, 0.0, 1.0])

        if data_folder_idx==0: # 遍历第一次需要将coco的文件头部信息加入
            coco = dict()
            coco["images"] = []
            coco["type"] = "instance"
            coco["categories"] = []
            coco["annotations"] = []

            for obj_class in class_to_name:
                category = dict([
                    ("supercategory", "object"),
                    ("id", obj_class),
                    ("name", class_to_name[obj_class])
                ])

                coco["categories"].append(category)

            obj_count = 0
            img_count = 0

        pbar = tqdm(enumerate(zip(list(annotations_gt['scene_gt'].items()), 
                                  list(annotations_gt['scene_gt_info'].items()),
                                  list(annotations_gt['scene_camera'].items()),)), 
                                   total=len(annotations_gt['scene_gt_info']))
        # scene_gt_info ---> "1": [{"bbox_obj": [206, 126, 132, 194]},{...}...]
        # scene_gt ---> "1": [{"cam_R_m2c": [x,x,x,x,x,x,x,x,x], "cam_t_m2c": [x,x,x], "obj_id": 1},{...}...]
        # image_index, objects = zip(scene_gt_info, scene_gt)
        for image_index, objects in pbar: # images_index是枚举inx，objects是字典拼接
            objects_gt, objects_gt_info, objects_camK = objects[0], objects[1], objects[2] # 取字典键对应的内容，这里的object[0]和[1]其实就是取键["1", "1"]的值
            # filename = "{:06}".format(image_index) + '.jpg'
            # height, width = cv2.imread(data_path + '/rgb/' + filename).shape[:2]

            # --- 替换开始 ---
            img_id_str = "{:06}".format(image_index)
            
            # 定义两种可能的路径
            path_png = os.path.join(data_path, 'rgb', img_id_str + '.png')
            path_jpg = os.path.join(data_path, 'rgb', img_id_str + '.jpg')
            # 自动判断哪个存在
            if os.path.exists(path_jpg):
                real_path = path_jpg
                filename = img_id_str + '.jpg'
            elif os.path.exists(path_png):
                real_path = path_png
                filename = img_id_str + '.png'
            else:
                # 两个都没有，跳过或者打印错误
                print(f"找不到图片: {img_id_str} (既不是jpg也不是png)")
                continue
            # 读取图片
            image_read = cv2.imread(real_path)
            if image_read is None:
                print(f"无法读取文件: {real_path}")
                continue
                
            height, width = image_read.shape[:2]
            image = dict([
                ("image_folder", data_folder), # image_folder用于取对应相机内参，实际没用
                ("id", img_count), # 图像id
                ("file_name", filename),
                ("height", height),
                ("width", width),
            ])
            if type == "real":
                image.update({'type': "real"})
            else:
                image.update({'type': "syn"})

            coco["images"].append(image)

            for object_gt, object_gt_info, object_camK in zip(objects_gt[1], objects_gt_info[1], [objects_camK[1]]):
                if object_gt_info['visib_fract'] > 0:
                    annotation = dict([
                        ("image_id", img_count),
                        ("id", obj_count), # 物体id
                        ("bbox", object_gt_info["bbox_visib"]), # rgb图像坐标 [xmin,ymin,width,height]
                        ("area", object_gt_info["bbox_visib"][2] * object_gt_info["bbox_visib"][3]), # 坐标面积
                        ("iscrowd", 0),
                        ("category_id", object_gt["obj_id"]-1), # 物体类别 这里scene_gt.json中类别是2，所以-2保持与class_to_name一致
                        ("R", object_gt["cam_R_m2c"]), # 3x3旋转矩阵 9个数
                        ("T", object_gt["cam_t_m2c"]), # 3x1偏移向量x,y,z
                        ("camK", object_camK["cam_K"])
                    ])
                    obj_count += 1
                    coco["annotations"].append(annotation)
            img_count += 1
        pbar.close()

    with open(outfile, "w") as file:
        json.dump(coco, file)
    return outfile

if __name__ == "__main__":
    convert_trocar2coco(split='val', type='syn', datapath="./datasets/bop_dataset")

