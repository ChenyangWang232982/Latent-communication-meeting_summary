# AMI 数据预处理

[English](README.md)

数据预处理只保留 AMI 入口，从 QMSum 的 Product 数据读取发言和总体参考摘要。
默认不按长度筛选，通过固定种子 7 无放回抽取最多 100 场。不足 100 场时导出全部合格会议。
在项目根目录运行 `python -m data_preprocess.prepare_ami`。输出的 JSONL、样本数量和逐项
配置均可在对应输出目录查看。已有输出可用 `--overwrite` 显式覆盖。

## 命令示例

### 数据预处理

```bash
git clone https://github.com/Yale-LILY/QMSum.git external/QMSum
```

```bash
python -m data_preprocess.prepare_ami
```
