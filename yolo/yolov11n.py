from ultralytics import YOLO

def train_yolo_model(yaml_path):
    """
    启动 YOLOv11 目标检测模型的训练。
    """

    # 1. 加载模型架构与预训练权重
    model = YOLO('yolo11n.pt')

    # 2. 启动训练流程
    print("开始训练 YOLOv11 模型...")
    results = model.train(
        data=yaml_path,
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        project='breast_detection',
        name='yolo11n_crop',
        workers=4
    )

    print("训练结束！最佳模型权重保存在 breast_detection/yolo11n_crop/weights/best.pt")


if __name__ == "__main__":
    YAML_PATH = "./breast_crop.yaml"

    train_yolo_model(YAML_PATH)