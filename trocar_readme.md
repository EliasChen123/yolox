# trocar 训练说明文档

## 数据准备
### 代码路径
yolox根目录/tools/trocar2coco.py
### 注意事项
按照下面的格式将数据放置在：yolox根目录/datasets/下面
```python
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
```
需要准备两组数据，一组用于训练，一组用于测试，根据原本数据中的000000~000005文件夹进行划分
如：000000~000004用于训练，共5000张；000005用于测试，共1000张
训练文件夹放置在train_pbr路径下，测试数据放置在val_pbr路径下
形式如下：
```python
"""
bop_dataset
    |
    train_pbr
    |    |
    |    000000
    |    |    |
    |    |    ...
    |    |
    |    000001
    |    |    |
    |    |    ...
    |    ...
    val_pbr
    |    |
    |    000005
    |    |    |
    |    |    ...
    |    |
    |    000006
    |    |    |
    |    |    ...
    |    ...
    
"""
```
注意：每一个文件夹000000里面的数据要按照上面示例排布，要不然读不到数据
json数据排布要按照示例进行编写，在datasets/bop_dataset中有小示例，可以参考
### 训练数据生成
打开数据生成代码trocar2coco.py查看
您需要修改位于124行的函数参数
convert_trocar2coco(split='val', type='syn', datapath="./datasets/bop_dataset")
其中：
*   split：可以选"train"和"val"，分别生成train的json和验证val的json，这两个在训练时都需要
*   type: 可以选"real"和"syn"，对训练没有影响，仅仅是用于记录数据是真实数据还是虚拟合成数据的标签，用于以后好分辨
*   datapath: 尽量别修改，这是生成json的路径，训练也会依赖该路径
完成修改后，请将conda切换到yolox的环境，然后执行下面命令：
```python
python tools/trocar2coco.py
```
确保修改split为train和val，分别执行上述命令，在bop_dataset下生成：
*   instances_train_syn.json    用于训练
*   instances_val_syn.json      用于模型训练时的验证精度

## 训练
### 训练准备
请不要修改生成的训练json文件名，如果修改了，则需要同时修改:yolox根目录/tools/train.py中的：
*   _TRAIN_ANN字典中"trocar": "instances_train_syn.json"
*   _VAL_ANN字典中"trocar": "instances_val_syn.json"

### 训练指令
```shell
python -m  yolox.tools.train -n yolox-s-object-pose --dataset trocar -c weights/yolox6d-s-ycbv.pth -d 1 -b 6 --fp16 -o --task object_pose
python -m  yolox.tools.train -n yolox-x-object-pose --dataset trocar -c weights/yolox6d-x-ycbv.pth -d 1 -b 2 --fp16 -o --task object_pose
python -m  yolox.tools.train -n yolox-x-object-pose --dataset trocar -c YOLOX_outputs/yolox_x_object_pose/epoch10__ckpt.pth -d 1 -b 2 --fp16 -o --task object_pose --resume
nohup python -m yolox.tools.train -n yolox-x-object-pose --dataset trocar -c YOLOX_outputs/yolox_x_object_pose_trocar_pretrained/best_ckpt.pth -d 1 -b 2 --fp16 -o --task object_pose max_epoch 100 > train.log 2>&1 &
```
其中-c表示预训练存档存放的路径，默认放在weights路径下，如需其他预训练存档，则需要前往github的代码官网下载：
https://github.com/TexasInstruments/edgeai-yolox/blob/main/README_6d_pose.md

-d 表示有几张显卡
-b 表示并行输入显卡多少图像，yolox-x使用2大概占用显存20g，yolox-s使用8大概占用显存21g，根据显卡显存来输入

### 注意事项
训练中图像对应的相机内参应该保持一致，否则会影响验证精度指标（仅影响验证，不影响模型训练）
如果已知哪些内参发生改动，就需要修改验证的代码，位置在：
yolox根目录/yolox/evaluators/object_pose_evaluator.py 152行

### 需要改进的代码
目前yolox6d显示效果需要cad model，实际任务是没有cad model，所以需要编写一个无需cad model也能显示3d框的函数
地址在：yolox根目录/yolox/utils/plots.py中287行

## 推理
### 推理准备
将需要测试推理的图像放在datasets/demo_images下，如：
datasets/demo_images/000000.png, datasets/demo_images/000001.png, ...
然后修改yolox根目录下trocar_inference.py中的4行：
```python
model_type = "yolox-s" # 输入yolox-s或者yolox-x两种之一
model_weight = "./YOLOX_outputs/yolox_s_object_pose/latest_ckpt.pth"
images_dir = "./datasets/demo_images/"
score_thr = 0.45 # 得分过滤
```
其中model_type选择训练的是yolox-s还是Yolox-x两种模型之一。
model_weight是训练完得到的存档，后缀为pth结尾，通常位于YOLOX_outputs下。
images_dir就是上面设置的读取测试图像的路径。

### 推理指令
```shell
python trocar_inference.py
```

