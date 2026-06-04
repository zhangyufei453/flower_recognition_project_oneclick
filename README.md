# 花卉识别完整项目（一键运行版）

这个版本可以直接一键跑通：**生成演示数据 → 划分数据集 → 训练模型 → 自动预测一张图片**。  
后续你也可以把演示数据换成自己的真实花卉照片。

## 一键运行

Windows 下双击：

```text
scripts/run_all_demo_windows.bat
```

或者在项目根目录运行：

```bash
python run_project.py
```

如果你用的是 Anaconda 环境：

```bash
F:\Anaconda\Anaconda3\envs\pytorch\python.exe run_project.py
```

## 项目结构

```text
flower_recognition_project_oneclick/
├── run_project.py                    # 一键运行入口
├── requirements.txt                  # 依赖库
├── data/
│   ├── raw/                          # 你自己的真实花卉图片放这里
│   └── README.txt
├── outputs/                          # 模型和训练结果输出目录
├── scripts/
│   ├── run_all_demo_windows.bat       # Windows 一键运行
│   ├── run_app_windows.bat            # 启动网页演示
│   └── run_train_realdata_windows.bat # 用真实数据训练
└── src/
    ├── make_demo_dataset.py           # 自动生成演示花卉图片
    ├── split_dataset.py               # 划分 train/val/test
    ├── train.py                       # 训练模型
    ├── predict.py                     # 单张图片预测
    ├── batch_predict.py               # 批量预测
    ├── app_streamlit.py               # 网页演示
    ├── download_flowers102.py         # 可选：下载公开 Flowers102 数据集
    ├── models.py                      # 模型定义
    └── utils.py                       # 工具函数
```

## 使用自己的真实数据

把图片放成这种结构：

```text
data/raw/
├── rose/
│   ├── 001.jpg
│   └── 002.jpg
├── tulip/
│   ├── 001.jpg
│   └── 002.jpg
└── sunflower/
    ├── 001.jpg
    └── 002.jpg
```

然后运行：

```bash
python src/split_dataset.py --raw_dir data/raw --out_dir data/flowers_split --overwrite
python src/train.py --data_dir data/flowers_split --model resnet18 --epochs 20 --batch_size 32 --img_size 224 --num_workers 0
```

如果要使用 ImageNet 预训练权重，可以加：

```bash
--pretrained
```

首次使用预训练权重可能需要联网下载模型参数。

## 网页演示

训练完成后运行：

```bash
streamlit run src/app_streamlit.py
```

或者双击：

```text
scripts/run_app_windows.bat
```

## 输出结果

训练结果会保存到：

```text
outputs/
├── best_model.pth
├── last_model.pth
├── labels.json
├── history.csv
├── loss_curve.png
├── accuracy_curve.png
└── test_result.txt
```

## 说明

本项目内置的演示数据是用程序画出来的花卉图像，目的是让代码可以一键跑通。  
如果要做真正有实用价值的花卉识别，请换成真实花卉照片数据集，或者运行 `src/download_flowers102.py` 下载 Flowers102。
