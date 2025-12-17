液压吊车数据集 1分类，Crane(液压吊车)。数据集来源于电力数据，可用于YOLO的目标检测。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/85f0d8662f7147cbb05183b8f3c29569.png)


图片共2363张。数据集按7：1：2分配。其中 训练集1648张图片，测试集477张图片，验证集238张。
该数据包含yolo的txt和VOC的xml格式![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b010f9212eee4708af9eb471a1655977.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f3f5111e11504b319da6a22985aa40eb.png)
训练  YOLOv8训练液压吊车数据集，进行评估和结果可视化，我们将从环境设置、数据预处理、模型训练、评估以及简易用户界面开发几个方面进行详细说明。

以下文字及代码仅供参考。

### 1. 环境设置

首先确保你的环境中安装了必要的依赖项。这里以YOLOv5为例（请根据实际情况调整为YOLOv8）。

#### 安装依赖

```bash
# 克隆YOLOv8仓库（请确认这是正确的URL）
git clone https://github.com/ultralytics/yolov8
cd yolov8

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备

组织你的数据集如下：

```
hydraulic_crane_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

创建`crane_data.yaml`文件来描述数据集路径和类别信息：

```yaml
train: ./hydraulic_crane_dataset/images/train/
val: ./hydraulic_crane_dataset/images/val/
test: ./hydraulic_crane_dataset/images/test/

nc: 1  # 类别数量
names: ['Crane']  # 类别名称
```

### 3. 模型定义与训练

开始训练过程。假设你已经下载了YOLOv8的预训练权重，如果没有，可以从头开始训练。

#### 开始训练

```bash
python train.py --img 640 --batch 16 --epochs 50 --data crane_data.yaml --weights yolov8s.pt --name hydraulic_crane_model
```

- `--img 640`: 输入图像尺寸。
- `--batch 16`: 每批次的图像数量。
- `--epochs 50`: 训练周期数。
- `--data crane_data.yaml`: 数据配置文件路径。
- `--weights yolov8s.pt`: 预训练权重文件路径（如果有）。
- `--name hydraulic_crane_model`: 保存模型的目录名。

### 4. 评估

训练完成后，可以对验证集或测试集进行评估：

```bash
python val.py --weights runs/train/hydraulic_crane_model/weights/best.pt --data crane_data.yaml --img 640 --task val
```

### 5. 结果分析与可视化

对于预测结果的可视化，可以使用如下命令：

```bash
python detect.py --weights runs/train/hydraulic_crane_model/weights/best.pt --source ./hydraulic_crane_dataset/images/test/ --save-txt --save-conf --project output --name detection_results
```

### 6. 用户界面开发（Flask应用）

构建一个简单的Flask应用用于展示检测结果。

#### Flask 应用代码

```python
from flask import Flask, request, render_template, send_from_directory
import torch
from PIL import Image
import os

app = Flask(__name__)
model = torch.hub.load('ultralytics/yolov8', 'custom', path='runs/train/hydraulic_crane_model/weights/best.pt')

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return "No file part"
        file = request.files['file']
        if file.filename == '':
            return "No selected file"
        if file:
            img = Image.open(file.stream)
            results = model(img)
            results.save(save_dir='static/detect_results')  # 保存检测结果图片到指定目录
            result_image_path = os.path.join('detect_results', os.listdir('static/detect_results')[0])
            return render_template('result.html', result_image=result_image_path)
    return render_template('index.html')

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

if __name__ == '__main__':
    app.run(debug=True)
```

#### HTML 文件

##### `index.html`

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Upload Image</title>
</head>
<body>
    <form action="/" method="post" enctype="multipart/form-data">
        Select image to upload:
        <input type="file" name="file" id="file">
        <input type="submit" value="Upload Image" name="submit">
    </form>
</body>
</html>
```

##### `result.html`

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Result</title>
</head>
<body>
    <h1>Detection Result:</h1>
    <img src="{{ url_for('serve_static', filename=result_image) }}" alt="Detection Result">
</body>
</html>
```

### 解释

1. **环境设置**：通过克隆YOLOv8仓库并安装其依赖项来设置工作环境。
2. **数据准备**：将数据集按比例分为训练集、验证集和测试集，并为每个子集创建相应的目录结构。同时创建一个`crane_data.yaml`文件来描述数据集路径和类别信息。
3. **模型训练**：使用YOLOv8提供的`train.py`脚本进行模型训练，指定了输入图像大小、每批图像数量、训练周期数等参数。
4. **评估**：训练完成后，使用`val.py`脚本对模型进行评估，检查其在验证集上的性能。
5. **结果分析与可视化**：使用`detect.py`脚本对测试集中的图像进行推理，并保存结果图像。
6. **用户界面开发**：创建了一个简单的Flask应用，允许用户上传图片并显示检测结果。

使用YOLOv8训练液压吊车数据集，并开发一个简易的用户界面来展示检测结果。请根据实际情况调整上述代码中的路径和其他细节
