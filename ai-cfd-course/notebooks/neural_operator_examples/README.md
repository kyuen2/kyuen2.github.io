# Athena 神经算子：代码与 HTML

本包包含 DeepONet、FNO、PINO 的 Python 实现、五个 Notebook、七个离线 HTML 页面、训练配置和测试代码。

**不包含** PowerPoint、PDF、已训练权重、原始模拟输出、处理后数据缓存或保存的预测数组。HTML 与 Notebook 中已经嵌入的结果图和文字输出保留，可直接阅读。

## 阅读

打开 `html/index.html`。训练结果见 `html/results.html`；公式和图片已嵌入，无需联网。Notebook 保留代码和以前执行得到的输出；保存的输出不是可加载的模型参数。

## 重新训练

需要 Python 3.10 或更新版本，以及包含 `mach2d/M1`—`M15` 的 Athena runs 目录。在解压目录中运行：

```bash
python -m pip install -r requirements.txt
export ATHENA_RUNS_ROOT=/path/to/athena-public-version/runs
python -m athena_ops.data --runs-root "$ATHENA_RUNS_ROOT" --cache-dir cache/r64 --resolution 64
python train_deeponet.py --config configs/deeponet_results.json
python train_fno.py --config configs/fno_results.json
python train_pino.py --config configs/pino_results.json
python analyze_results.py
python build_notebooks.py --execute
```

最后两步需要前三个训练任务生成的检查点和结果。`configs/*_results.json` 使用项目内相对路径，生成与分析脚本对应的输出目录。重复训练请选择新的输出目录，或保留先前结果。

Notebook 中的 `RUN_TRAINING=False` 用于读取已有模型；本包没有权重，因此重新执行这些单元前需完成训练或另行提供相应模型。只阅读 HTML 和保存的 Notebook 输出不需要数据或权重。

## 测试

```bash
python -m pytest -q
```

单元测试使用合成的小型输入，不要求原始模拟数据。`check_package.py` 用于带有数据、模型和结果数组的完整实验目录，不适用于尚未准备这些文件的代码包。

## 内容

- `athena_ops/`：数据读取、网络、物理残差、训练与作图。
- `train_*.py`：训练入口。
- `configs/`：训练配置。
- `notebooks/`：五个代码与解释 Notebook。
- `html/`：七个离线页面，保留训练结果图。
- `tests/`：单元测试。
- `requirements.txt`、`environment.json`：依赖要求与原运行环境。

模型学习当前守恒状态到下一时刻状态的映射。实际数据为周期压缩性流动，保留密度、各方向动量和总能量。PINO 使用 FNO 结构并加入守恒型 Euler 积分残差；详细说明见各页面。
