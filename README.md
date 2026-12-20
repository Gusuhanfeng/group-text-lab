# Group Text Lab

对具有共同来源或主题的文本做分组交叉验证。相同 group 始终在同一折，词表和 IDF 只在训练折上拟合。比较字符、词组两类特征与线性 SVM、逻辑回归的 12 种配置。

## 运行

使用 Python 3.11 或 3.12，在虚拟环境中执行

    python -m pip install -r requirements.txt
    python -m unittest -v
    python bench.py --workers 4 --out runs/demo.json

默认运行合成样例，用于检查环境。使用有权处理的本地 CSV 时执行

    python bench.py --csv local.csv --folds 5 --workers 4 --out runs/trial01.json

CSV 采用 UTF-8，首行为 text,label,group。至少提供与折数相同数量的组，各训练折须覆盖全部类别。输出按合并折外预测的宏平均召回率排序。比较不同配置后，另用未参与选参的组估计泛化性能。输出文件使用新名称以保留历史结果。

## 协作

在各自的分支修改 bench.py 中的 model 或参数网格，为新增功能编写测试。提交 PR 时写明特征、分组方式、随机种子及相对基线的变化。默认只跟踪工程文件。新增模块时在 .gitignore 中单独列出对应文件。请勿提交原始文本、权重、凭据或逐条预测。
