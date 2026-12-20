# Name That LLM · 组内实验

私有仓库。只向同一支 Kaggle 队伍的成员开放。[比赛规则](https://www.kaggle.com/competitions/name-that-llm/rules) · [代码来源与许可](competition/NOTICE.md)

| 目的 | 入口 | 所需资源 |
|---|---|---|
| 复核第 73、74 轮选参和宏召回增量 | competition/replay.py | 已附聚合计数，CPU 即可 |
| 从官方训练集调参、生成折外预测 | competition/tune.py | train.csv，CPU |
| 复现已计分的 LP22 | [LP22](competition/fusion/local31/LP22.ipynb) | Kaggle 断网双 T4 和原始输入 |
| 测试动态 GLM 预算与同题校正 | [V8](competition/fusion/local60/Priority60Preview.ipynb) | Kaggle 断网双 T4 和原始输入 |

## 本地环境

开发环境为 Python 3.12，Windows x64。从仓库根目录打开 PowerShell。

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r competition/requirements.txt
    python -m unittest -v
    cd competition
    python replay.py

Linux 或 macOS 的激活命令为 source .venv/bin/activate。后续命令均在 competition 下执行。replay.py 用按题按类别聚合的正确数与总数，校验两轮参数选择、两个种子和五种场景的均值，无需重训大模型。

## 从训练集开始调参

在[官方数据页](https://www.kaggle.com/competitions/name-that-llm/data)加入比赛并下载数据。将 train.csv 放到 competition/data/，保留 id、prompt_id、text、model 四列。也可用 --train 指定其他路径。

    python tune.py --workers 5 --folds 5 --C 0.25 1 4 --style 0 0.15 0.3 --out runs/base
    python tune.py --workers 2 --C 0.5 2 --style 0.05 0.1 --out runs/fine

每折单独学习字符或词组 TF-IDF 与线性 SVM。文体分支将大部分单词替换为大小写标志和长度，保留功能词、标点与空格。style 控制文体分支的分数占比，设为 0 可作对照。C 越小正则越强。相同题目的回答放在同一折。内存紧张时降低 workers。

scores.csv 按所有折外预测的 18 类宏召回率排序，oof.csv 按原始 id 对齐各配置的预测。使用新的输出目录避免覆盖。首条命令的 18 组参数中，字符模型 C=1、style=0.15 得到本地 0.337827。调参时固定折数，另留未参与调参的题目复核。CPU 基线与 Kaggle 全量模型使用的特征不同。

## 在 Kaggle 复现

1. 从 [paysis 的原始 Notebook](https://www.kaggle.com/code/paysis/ntl-743-pub27lp20) 的版本历史选择 V1，使用 Copy & Edit 保留资源。以私有草稿导入上表对应的 ipynb。
2. 在 Input 面板逐项检查比赛、模型、数据集和其他 Notebook 的输出。V8 对应的 41 条资源记录见 [v8-inputs.json](competition/v8-inputs.json)。按来源和版本核对，导入文件不保证自动绑定，需要单独授权的输入由各自账号获取。
3. 选择 GPU T4 ×2，关闭 Internet。第三方依赖及可执行程序仅在 Kaggle 断网环境中运行。保存私有版本并检查日志和 submission.parquet。V8 公开预览应出现 PRIORITY60_REAL_GLM_OK，核对 183 条校验样本的配对流程。预览使用简化上游，隐藏集由平台正式重跑。
4. 正式提交前与队友核对额度。LP22 历史 Public Score 为 0.754。V8 是已提交的实验版本，查看[计分页](https://www.kaggle.com/competitions/name-that-llm/submissions)确认状态。

## 进阶实验与目录

- policy60.py 调整 GLM 预算，build60.py 从 Calibrated43 构建 Priority60。preview67.py 加入真实 GLM 配对校验。已有可直接导入的版本。
- fusion/local68 下的 V9、V10、V11 分别改变基础校正强度、模型家族权重与长度权重。fusion/local71/V10d 按同题数量启用校正。它们是本地候选，未正式计分。
- grid73.py 搜索容量约束、图迭代和文体融合共 36 组参数。grid74.py 在回答更少、复核预算更低时重测。核心实现位于 methods73.py。每轮 100 道题选参，50 道题复核，两个分组种子。历史复核题多次复用。
- 复跑历史重型网格时安装 advanced.txt。Windows 另需 MinGW-w64，在 competition 运行 g++ -O3 -shared -o qa/distinct.dll qa/distinct.cpp。将合法取得的同版本中间特征和折外预测放回对应路径，再运行 python preflight.py。缺少缓存时先使用 tune.py，仓库不分发大模型资产、逐条分数或二进制程序。
- 检查通过后，在新的工作副本依次运行 python grid73.py、python audit73.py 73、python grid74.py、python audit73.py 74。改 grid73.py 的 configs 和 ThreadPoolExecutor 控制搜索范围和线程。各轮会复用已有分片，改参数后换工作副本或实验目录。
- 其余编号脚本保留历史实验和构建链，部分需要独立 GPU 环境、上游输入或历史时间窗口。weights/ 对应本地模型目录。根目录 bench.py 用合成数据做通用测试。

## 协作

从 main 创建个人分支，记录代码版本、分组种子、配置、对照组和各场景增量。用 PR 共享代码与汇总指标。提交前检查 git diff 和待提交文件，不上传凭据、竞赛文本、模型权重或逐条预测。
