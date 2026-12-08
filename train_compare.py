from ultralytics import YOLO

# 我们这次体验三个大小不同的模型
models_to_test = ['yolov8n.pt', 'yolov8s.pt']

for model_name in models_to_test:

 print(f"\n==================================================")
 print(f"开始训练模型: {model_name}")

 # 加载模型
 model = YOLO(model_name)

 # 开始训练（使用官方内置的 coco128 数据集，纯 CPU 跑 5 轮）
 results = model.train(
    data='coco128.yaml', 
    epochs=5,          # 为了快点看结果，跑 5 轮就行了
    imgsz=640,
    device='cpu'   )
print("两个模型都训练完啦！快去 runs/detect/ 目录下看看对比吧！")