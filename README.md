# voice_clip

体育解说视频半自动剪辑与转写工具。

这个项目面向整场比赛或长视频素材，按解说语音中的长停顿近似识别攻防回合边界，批量切出约 `20-30` 秒的长片段，并为每个片段生成同名 `json` 转写文件，方便后续人工筛选。

## 功能

- 使用 `ffmpeg` 提取并预处理音频
- 使用 `Silero VAD` 检测解说语音片段
- 根据解说长停顿推断回合边界，生成较完整的进攻回合片段
- 使用 `faster-whisper` 做中英文转写
- 输出：
  - `commentator_0001.mp4`
  - `commentator_0001.json`

`json` 示例：

```json
{
  "commentator": "yang-jian",
  "transcript": "......",
  "start_sec": 40.0,
  "end_sec": 65.0,
  "duration_sec": 25.0,
  "source_video": "game.mp4",
  "language": "zh"
}
```

## 项目结构

- `process_clips.py`: 主脚本
- `requirements.txt`: Python 依赖

## 环境要求

- Python 3.12+
- FFmpeg / FFprobe
- CUDA 可选，使用 GPU 转写时推荐

## 部署

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

如果需要 GPU 版 PyTorch，可先安装 CUDA 对应版本：

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

首次运行会下载：

- `Silero VAD`
- `faster-whisper` 对应模型

如果服务器访问 Hugging Face 较慢，可设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 用法

### 中文解说

```bash
python process_clips.py \
  "/path/to/game.mp4" \
  yang-jian \
  --device cuda \
  --whisper-model small \
  --language zh \
  -o "/path/to/output"
```

### 英文解说

```bash
python process_clips.py \
  "/path/to/game.mp4" \
  mike-breen \
  --device cuda \
  --whisper-model base.en \
  --language en \
  -o "/path/to/output"
```

## 主要参数

- `--output-dir`: 输出目录，默认 `clips/`
- `--whisper-model`: Whisper 模型名；中文建议 `small`，英文可用 `base.en`
- `--device`: `auto` / `cpu` / `cuda`
- `--compute-type`: 默认 `int8`
- `--language`: `zh` 或 `en`
- `--min-duration`: 最短片段时长，默认 `20`
- `--max-duration`: 最长片段时长，默认 `30`
- `--target-duration`: 超长片段裁剪的目标时长，默认 `25`
- `--possession-gap`: 认为是回合切换的最小解说停顿时长，默认 `1.15`
- `--keep-work`: 保留中间音频文件

## 输出说明

脚本会尽量产出大量 `20-30s` 的长片段，并尽可能让每段包含一个较完整的进攻回合。但这是基于语音停顿的启发式切片，不保证完全等同于真实战术回合，因此仍建议人工复核。

## 注意事项

- 不要提交或上传 `.venv/`
- 输出目录 `clips/` 默认被 `.gitignore` 忽略
- 如果整场比赛风格特殊，可尝试微调 `--possession-gap`
