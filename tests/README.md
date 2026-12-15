# 核心单元测试说明（`tests/`）

本目录保留核心离线功能与可解释性测试（`python -m pytest -q` 直接运行）。2026-10–11 期间产生的 318 个重型合同/假盘/预算/控制流测试已归档至 `legacy/defensive_engineering_202611/tests/`。

- `test_data.py`：清单构建、采样率/帧读取、说话人/会话隔离划分逻辑测试
- `test_models.py`：语音与视觉分支结构前向与输出维度测试
- `test_training.py`：小型合成训练—选模—独立测试—五折汇总管线测试
- `test_frozen_features.py`：跨折冻结特征提取与对齐测试（兼作可解释性测试基础夹具）
- `test_joint_and_oof_fusion.py`：双温共享校准 `NeutralCalibratedPoeHead`、3 折 OOF 折叠共适应与一次性测试评测门控单元测试
- `test_summarize_locked_5fold.py`：五折汇总器对 `fit/` 与 `outer_fit/` 路径及精确 McNemar 检验聚合测试
- `test_xai_and_robustness.py`：16 步积分梯度、关键点掩膜、15 项扰动压测与跨语料迁移测试
- `test_interpretability_trace.py`：中间层激活记录与回放一致性测试
- `test_interpretability_input_attribution.py`：输入归因与能量匹配时窗对照测试
