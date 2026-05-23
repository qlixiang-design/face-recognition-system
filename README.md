# 人脸识别系统

这是一个适合在 PyCharm 里运行的本地人脸识别小系统，支持：

- 摄像头实时预览
- 录入新人脸样本
- 一键训练识别模型
- 实时识别人脸并显示姓名和置信度

## 运行环境

建议使用 Python 3.10 或 3.11。

本项目已经包含本地虚拟环境 `.venv`。如果 PyCharm 没有自动识别：

1. 打开 `File > Settings > Project > Python Interpreter`。
2. 选择 `Add Interpreter > Add Local Interpreter`。
3. 选择 `.venv\Scripts\python.exe`。

在 PyCharm 的 Terminal 中执行：

```powershell
pip install -r requirements.txt
```

## 启动系统

在 PyCharm 中运行：

```powershell
.\.venv\Scripts\python.exe main.py
```

也可以在 PyCharm 右下角选择项目解释器为 `.venv\Scripts\python.exe`，然后右键 `main.py`，选择 `Run 'main'`。

## 使用步骤

1. 点击“打开摄像头”。
2. 在姓名输入框里输入一个人的名字。
3. 点击“录入人脸”，保持脸部在画面中央，系统会自动采集多张样本。
4. 点击“训练模型”。
5. 点击“开始识别”，系统会在画面中标出识别结果。

## 测试

可以运行下面的命令检查核心训练和识别流程：

```powershell
.\.venv\Scripts\python.exe smoke_test.py
```

## 文件说明

- `main.py`：程序入口。
- `face_recognition_system/app.py`：桌面界面。
- `face_recognition_system/detector.py`：人脸检测。
- `face_recognition_system/storage.py`：人员信息和样本路径管理。
- `face_recognition_system/trainer.py`：训练 LBPH 人脸识别模型。
- `face_recognition_system/recognizer.py`：加载模型并进行实时识别。
- `data/faces/`：采集到的人脸图片。
- `models/face_model.yml`：训练后的模型文件。

## 注意事项

- 第一次识别前必须先录入至少一个人并训练模型。
- 光线越稳定、脸部越正，识别效果越好。
- 如果 `cv2.face` 不存在，通常是安装成了 `opencv-python`，请改装 `opencv-contrib-python`：

```powershell
pip uninstall opencv-python opencv-contrib-python -y
pip install -r requirements.txt
```
