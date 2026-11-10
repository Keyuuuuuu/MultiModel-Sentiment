# 视听情绪识别

在 CREMA-D 与 IEMOCAP Full4 上研究语音、面部视频及其融合。训练、验证和测试按人物或会话隔离，使用验证集选模，再单独运行测试和五折汇总。

- `src/avemotion/`：清单、媒体预处理、WavLM 和 CLIP 分支、训练、指标和五折汇总。
- `scripts/`：数据准备及实验入口。数据集需从各自授权来源取得。
- `configs/`：模型、训练与评测配置。
- `tests/`：使用合成输入或小型随机模型的离线检查。

使用 Python 3.11–3.13。从仓库根目录运行：

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m avemotion.manifest --help
python -m avemotion.prepare --help
python -m avemotion.splits --help
python -m avemotion.train fit --help
python -m avemotion.train test --help
python -m avemotion.aggregate --help
```

例如，准备 CREMA-D 的配对输入和固定划分：

```sh
python scripts/fetch_face_detector.py
python -m avemotion.manifest --dataset crema --root /path/to/CREMA-D --output data/crema_raw.jsonl
python -m avemotion.prepare --manifest data/crema_raw.jsonl --output-dir data/crema_npz --output-manifest data/crema_prepared.jsonl --max-seconds 3 --frames 16 --face-model weights/face_detection_yunet_2023mar.onnx
python -m avemotion.splits --manifest data/crema_prepared.jsonl --output data/crema_splits.json --seed 2026
```

IEMOCAP 双人视频需要经过核验的目标说话人 ROI 与时间对齐。语音分支可以用 `scripts/prepare_iemocap_audio_only.py` 独立准备输入。首次加载预训练编码器需要下载对应权重。
