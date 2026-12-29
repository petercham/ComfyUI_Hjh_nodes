# 第三方许可登记（THIRD-PARTY-NOTICES）

本仓吸收第三方开源代码时，按其许可保留版权与许可声明；吸收范围、版本与来源
以本文件登记为准。新增吸收须在此追加条目，不得静默并入。

## 1. ComfyUI_BiRefNet_ll（lldacing）— MIT

- 上游仓库：https://github.com/lldacing/ComfyUI_BiRefNet_ll.git
- 吸收版本：v1.1.4
- 许可：MIT License（Copyright (c) 2024 lldacing），全文如下。
- 吸收范围（本仓 `predict/birefnet/`，逐字搬运仅改 import 路径 / 裁旧版分支；
  每个搬入 `.py` 文件首行带 SPDX 归属头注）：
  - `predict/birefnet/models/**`（除上游死文件 `prompt_encoder.py`）
  - `predict/birefnet/config.py`
  - `predict/birefnet/dataset_const.py`（仅提取上游 `birefnet/dataset.py` 的
    `class_labels_TR_sorted` 常量，训练类与顶层导入不搬）
  - `predict/birefnet/nodes.py`（源 `birefnetNode.py`：六个节点类 + 辅助函数；
    裁除 `birefnet_old` 的 `.pth` 遗留权重分支与 `check_state_dict`，只支持
    safetensors v1；`folder_paths` 的 `"birefnet"` 目录键注册从上游
    `__init__.py` 迁入顶部）
  - `predict/birefnet/util.py`（源 `util.py` 逐字搬运）
- 未吸收：`birefnet_old/` 整包、上游 `image_proc.py`、`utils.py` 训练残留、
  备份文件（`*.241230`）、`doc/`、`example/`、`.github/`、`pyproject.toml`、
  上游 `__init__.py` 的 `sys.path` hack。
- 权重口径：模型权重不入仓，仍由 `AutoDownloadBiRefNetModel` 从 HuggingFace
  下载至宿主 `models/BiRefNet/`；`folder_paths` 的 `"birefnet"` 目录键保持不变，
  用户 `extra_models_config` 既有配置继续生效。
- `.pth` 公告（用户可见）：吸收版只支持 safetensors v1 权重，`.pth` 遗留权重
  不支持。换取方式为用 `AutoDownloadBiRefNetModel` 下载对应 safetensors
  （与 `predict/birefnet/nodes.py` 现行报错文案一致）。
- 死声明已移除（NG-4）：`image_nodes.py` 中 `MakeForeground.INPUT_TYPES`
  的 `"birefnet_model": ("BIREFNET",)` 输入声明已由 NG-4 移除（其 `run()`
  从未接收该参数，见 NG-4 票 §3 兼容性评估结论）。

### MIT License 全文（上游 LICENSE）

```text
MIT License

Copyright (c) 2024 lldacing

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The code and models of BiRefNet are released under the MIT License.
```

## 2. BiRefNet 原作（ZhengPeng7）— MIT 注记

- BiRefNet 模型原作：ZhengPeng7（HuggingFace `ZhengPeng7/*` 权重仓库）。
- 上游 LICENSE 末注「The code and models of BiRefNet are released under the
  MIT License」；本仓吸收的上游代码所涉 BiRefNet 模型定义与权重同属 MIT 口径。
- 本仓仅搬运推理代码，不分发权重；权重使用仍以 `ZhengPeng7/*` 上游仓库的
  许可声明为准。
