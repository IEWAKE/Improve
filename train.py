from ultralytics import YOLO

if __name__ == '__main__':
    # ⚠️ 1. 加载模型：请确保这里的路径指向我们刚才写好的包含 P2 层的 yolov8n_p2.yaml 文件
    # 如果你放在了默认的 v8 目录下，路径类似下面这样。请根据你的实际路径调整！
    model = YOLO(r'/root/autodl-tmp/yolo/ultralytics-main/ultralytics/cfg/models/v8/4-yolov8-improve-DW.yaml', task="detect")  
    
    # 训练参数 ----------------------------------------------------------------------------------------------
    model.train(
        data=r'/root/ultralytics5.26/ultralytics/cfg/datasets/float.yaml',
        epochs=1000,          # (int) 训练的周期数
        patience=50,          # (int) 等待无明显改善以进行早期停止的周期数
        
        # ⚠️ 2. 显存防爆策略：P2 层在 1280 分辨率下极其吃显存，先用 16 试试。如果还是 OOM报错，降到 8 或 4。
        batch=16,             # (int) 每批次的图像数量
        imgsz=1280,           # (int) 输入图像的大小。1280 对小目标极好，但显存压力大。
        
        save=True,            # (bool) 保存训练检查点和预测结果
        save_period=-1,       # (int) 每x周期保存检查点
        cache=False,          # (bool) 是否将数据缓存到内存中
        workers=8,            # (int) 数据加载的工作线程数
        project='runs/train', # (str) 项目名称
        name='yolov8n_p2_plasticbag', # (str) 实验名称，改了个名字方便你区分结果
        exist_ok=False,       # (bool) 是否覆盖现有实验
        pretrained=False,     # (bool) 因为改了网络结构，预训练权重大概率不匹配，设为 False 从头训更好
        optimizer='auto',     # (str) 要使用的优化器
        verbose=True,         # (bool) 是否打印详细输出
        seed=0,               # (int) 随机种子
        deterministic=True,   # (bool) 是否启用确定性模式
        single_cls=False,     # (bool) 将多类数据训练为单类
        rect=False,           # (bool) 矩形训练
        cos_lr=False,         # (bool) 余弦学习率
        resume=False,         # (bool) 从上一个检查点恢复训练
        amp=False,            # (bool) 自动混合精度
        fraction=1.0,         # (float) 要训练的数据集分数
        profile=False,        # (bool) 启用速度分析
        freeze=None,          # (int | list) 冻结层
        
        # 分割与分类参数 (目标检测用不上，保持默认即可)
        overlap_mask=True,    
        mask_ratio=4,         
        dropout=0.0,          
        
        # 超参数 ----------------------------------------------------------------------------------------------
        lr0=0.01,             # (float) 初始学习率
        lrf=0.01,             # (float) 最终学习率
        momentum=0.937,       # (float) 动量
        weight_decay=0.0005,  # (float) 权重衰减
        warmup_epochs=3.0,    # (float) 预热周期
        warmup_momentum=0.8,  # (float) 预热初始动量
        warmup_bias_lr=0.1,   # (float) 预热初始偏置学习率
        box=7.5,              # (float) 盒损失增益
        cls=0.5,              # (float) 类别损失增益
        dfl=1.5,              # (float) dfl损失增益
        pose=12.0,            # (float) 姿势损失增益
        kobj=1.0,             # (float) 关键点损失增益
        label_smoothing=0.0,  # (float) 标签平滑
        nbs=64,               # (int) 名义批量大小
        hsv_h=0.015,          # (float) HSV-Hue增强
        hsv_s=0.7,            # (float) HSV-Saturation增强
        hsv_v=0.4,            # (float) HSV-Value增强
        translate=0.1,        # (float) 图像平移
        shear=0.0,            # (float) 图像剪切
        perspective=0.0,      # (float) 图像透视
        flipud=0.0,           # (float) 图像上下翻转
        mixup=0.0,            # (float) 图像混合
        
        # 🔥 3. 小目标核心数据增强策略 🔥
        scale=0.9,            # 【修改】从 0.5 改为 0.9。减少缩放导致的极小目标丢失
        copy_paste=0.5,       # 【修改】从 0.0 改为 0.5。增加小目标（如塑料袋）在图中的出现频率
        close_mosaic=10,      # 【修改】从 0 改为 10。最后10轮关闭马赛克，让模型适应真实自然图像分布
        mosaic=1.0,           # 【保持】100% 马赛克增强，让单张图里包含更多小目标尺度
        degrees=0.0,          # 【保持】不旋转，避免目标框变大包裹过多背景
        fliplr=0.5,           # 【保持】50% 左右翻转，最基础且有效的增强
    )