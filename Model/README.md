# 拾回 2.1 模型与运行环境配置说明

本目录包含项目训练的随机森林、逻辑回归、TF-IDF 词项权重，以及复现实验所需的代码和结果。与 [Dataset](../Dataset/README.md) 放在同一层。以下命令都在仓库根目录运行。这里只复现算法，不启动网站。

## 1. 直接验证已训练参数

安装 64 位 Python 3.13 后运行以下命令。此步骤只用标准库，无需下载视觉模型、安装依赖或联网。

```powershell
python -B Model/verify.py
```

脚本读取第 6 批数据和已训练参数，逐项核对命中数及平均倒数排名（MRR）。最后出现 PASS 表示三组结果均与 [实验记录](results/metrics.json) 一致。

|方法|首位命中 / 220|前三命中 / 220|MRR|
|---|---:|---:|---:|
|字符 TF-IDF|109|154|0.632587|
|逻辑回归|188|217|0.920985|
|随机森林|194|217|0.935606|

随机森林首位命中率为 88.18%，前三命中率为 98.64%。每次在 22 条同类模拟候选中排序。这两个数字不代表真实校园物品归还率。

## 2. 配置训练环境

实验环境为 Windows 11 x64、AMD Ryzen 9 7940HX、Python 3.13.7。全程使用 CPU，无需 CUDA 或独立显卡。下列 PowerShell 命令使用独立虚拟环境。依赖版本见 [requirements.txt](requirements.txt)。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Model/requirements.txt
.\.venv\Scripts\python.exe Model/train.py
.\.venv\Scripts\python.exe Model/ablate.py
```

请在副本中重新训练。train.py 会更新 parameters 下的两份参数及 results 下的 metrics.json、errors.json。ablate.py 仅打印各组结果。若系统只有 python 命令，可用 python -m venv .venv 创建环境。若安装时提示找不到指定版本，请核对 Python 位数、版本及所用镜像。仅检查训练好的模型可直接执行第 1 节。

## 3. 模型文件与实验方法

|文件|用途|
|---|---|
|[parameters/forest.json](parameters/forest.json)|80 棵训练好的决策树。各节点依次为左子节点、右子节点、特征索引、阈值和正类比例。左子节点为 −1 表示叶子。|
|[parameters/weights.json](parameters/weights.json)|idf 为训练集词项权重，weights 的首项是逻辑回归截距，其后为 11 个系数。|
|[results/metrics.json](results/metrics.json)|features 记录特征顺序，cv 和 forest_cv 为五折结果，model 为逻辑回归，forest 为随机森林，selected 记录选用模型。|
|[results/errors.json](results/errors.json)|独立测试中正确候选未排第一的查询、首位记录、正确记录与名次。|
|[results/photos.json](results/photos.json)|16 组固定图库测试的目标名次及汇总。|
|visual 目录|vision.npz 保存类别、颜色和整图向量，regions.npy 保存局部向量，patterns.npy 保存图案提示向量，board.npy 保存广场文本向量。|

matching.py 将描述相似度、区域一致性、日期接近度与颜色、标记、款式、楼层各自的相符和冲突编码为 11 维。train.py 用五折平均 MRR 选模。逻辑回归使用 L-BFGS，最多迭代 400 次，在 0.1、1、10 中选择 C，最佳为 10。随机森林最大深度为 10，随机种子为 42。按五折结果选用随机森林后，在第 0 至 4 批上重新拟合。

消融实验固定数据划分和森林参数。移除标记、移除日期和区域、移除款式和楼层时，首位命中数分别为 177、165、185，完整模型为 194。

## 4. 可选的图像与多模态实验

视觉网络沿用第三方预训练参数。仓库提供项目计算的向量索引及原始权重的 [SHA-256 清单](visual/sources.json)。第三方网络权重和分词配置首次使用时单独准备。先安装视觉依赖。

```powershell
.\.venv\Scripts\python.exe -m pip install -r Model/requirements-visual.txt
```

有拾回 2.1 便携版时，可从其 model 目录离线导入。请把示例路径换成实际路径。

```powershell
.\.venv\Scripts\python.exe Model/prepare_visual.py --local "D:\拾回2.1\CampusMatch\model"
```

没有便携版时，可改用下面的联网命令。脚本从上游取得 7 个文件并逐个校验，写入 Model/visual。若上游版本变更导致校验失败，请改用原版文件。准备成功后可离线推理。

```powershell
.\.venv\Scripts\python.exe Model/prepare_visual.py
```

运行固定图库测试和单次联合检索。

```powershell
.\.venv\Scripts\python.exe Model/evaluate_photos.py
.\.venv\Scripts\python.exe Model/demo.py
```

第一条命令更新 results/photos.json。固定图库内仅图、仅文字、图文联合的首位命中均为 16/16，样本规模较小。第二条用绿色保温杯演示前景提取、颜色聚类、图案与印字识别及候选评分，预期首位为 6.jpg。该演示使用 search.py 融合可用证据，分数用于排序。

## 5. 数据重建与第三方来源

原始数据和索引已随仓库提供。仅在需要重建时，在副本中依次执行 make_data.py、train.py、vision.py、regions.py、catalog.py、evaluate_photos.py。使用与上文相同的解释器并在脚本名前加 Model/。这些操作会覆盖对应的模拟数据、参数、索引和结果。图片素材须保留原文件。

- [Chinese-CLIP ViT-B/16](https://modelscope.cn/models/Xenova/chinese-clip-vit-base-patch16) 来自 OFA-Sys，使用 Xenova 量化 ONNX 版本。vision.py 计算 512 维图文向量。
- [U²-NetP](https://github.com/xuebinqin/U-2-Net) 使用 [rembg 发布的模型](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx)。regions.py 提取前景及三个重叠区域。
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 的 PP-OCRv4 检测和识别权重取自 [RapidOCR 1.4.4](https://pypi.org/project/rapidocr-onnxruntime/1.4.4/)。letters.py 负责文字区域筛选和 CTC 解码。
