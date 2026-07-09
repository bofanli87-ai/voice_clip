#!/usr/bin/env python3
"""
Sports commentary clipper.

Slice full broadcast video into ~20-30s possession-length clips, then transcribe.
No emotion/style classification — manual review downstream.

Usage:
    python process_clips.py game.mp4 yang-jian --language zh --whisper-model small
    python process_clips.py game.mp4 mike-breen --language en --whisper-model base.en
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DEFAULT_MIN_CLIP_SEC = 20.0
DEFAULT_MAX_CLIP_SEC = 30.0
DEFAULT_TARGET_CLIP_SEC = 25.0
POSSESSION_GAP_SEC = 1.15
PRE_ROLL_SEC = 1.5
MIN_CLIP_SPACING_SEC = 18.0


@dataclass
class SpeechSegment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class ClipResult:
    start: float
    end: float
    transcript: str


def run_ffmpeg(args: list[str], desc: str = "ffmpeg") -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{desc} failed:\n{result.stderr.strip()}")


def probe_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def extract_audio(video_path: Path, audio_path: Path) -> None:
    log.info("Extracting audio from %s", video_path.name)
    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vn",
            "-af",
            "highpass=f=80,lowpass=f=8000",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ],
        desc="audio extraction",
    )


def load_vad_model():
    log.info("Loading Silero VAD model")
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )
    return model, utils[0]


def detect_speech_segments(wav: np.ndarray, model, get_speech_timestamps) -> list[SpeechSegment]:
    tensor = torch.from_numpy(wav)
    timestamps = get_speech_timestamps(
        tensor,
        model,
        sampling_rate=SAMPLE_RATE,
        threshold=0.35,
        min_speech_duration_ms=250,
        min_silence_duration_ms=300,
        speech_pad_ms=80,
    )
    segments = [
        SpeechSegment(start=ts["start"] / SAMPLE_RATE, end=ts["end"] / SAMPLE_RATE)
        for ts in timestamps
    ]
    log.info("VAD found %d speech regions", len(segments))
    return segments


def find_possession_boundaries(
    speech_segments: list[SpeechSegment],
    min_gap: float = POSSESSION_GAP_SEC,
) -> list[float]:
    """
    Dead-ball boundaries: long pauses in commentator speech between possessions.
    Returns sorted boundary times (seconds).
    """
    if not speech_segments:
        return [0.0]

    boundaries = [0.0]
    for prev, nxt in zip(speech_segments, speech_segments[1:]):
        gap = nxt.start - prev.end
        if gap >= min_gap:
            boundaries.append((prev.end + nxt.start) / 2.0)
    return boundaries


def interval_has_speech(start: float, end: float, speech_segments: list[SpeechSegment]) -> bool:
    for seg in speech_segments:
        if seg.end <= start or seg.start >= end:
            continue
        overlap = min(seg.end, end) - max(seg.start, start)
        if overlap >= 0.8:
            return True
    return False


def normalize_clip_length(
    start: float,
    end: float,
    min_sec: float,
    max_sec: float,
    target_sec: float,
    total_duration: float,
) -> SpeechSegment | None:
    duration = end - start
    if duration <= 0:
        return None

    if duration < min_sec:
        pad = (min_sec - duration) / 2.0
        start = max(0.0, start - pad)
        end = min(total_duration, end + pad)
        duration = end - start
        if duration < min_sec:
            end = min(total_duration, start + min_sec)
            duration = end - start

    if duration > max_sec:
        end = start + target_sec
        duration = end - start

    if duration < min_sec or duration > max_sec:
        return None
    return SpeechSegment(start=start, end=end)


def build_possession_clips(
    speech_segments: list[SpeechSegment],
    total_duration: float,
    min_sec: float = DEFAULT_MIN_CLIP_SEC,
    max_sec: float = DEFAULT_MAX_CLIP_SEC,
    target_sec: float = DEFAULT_TARGET_CLIP_SEC,
    min_gap: float = POSSESSION_GAP_SEC,
) -> list[SpeechSegment]:
    """
    Build 20-30s clips aligned to possession boundaries (dead-ball speech gaps).
    """
    boundaries = find_possession_boundaries(speech_segments, min_gap)
    boundaries.append(total_duration)

    raw_intervals: list[SpeechSegment] = []
    for i in range(len(boundaries) - 1):
        start = max(0.0, boundaries[i] - PRE_ROLL_SEC)
        end = boundaries[i + 1]
        if end - start < min_sec * 0.75:
            continue
        if not interval_has_speech(start, end, speech_segments):
            continue
        raw_intervals.append(SpeechSegment(start=start, end=end))

    merged: list[SpeechSegment] = []
    i = 0
    while i < len(raw_intervals):
        start = raw_intervals[i].start
        end = raw_intervals[i].end
        j = i
        while (end - start) < min_sec and j + 1 < len(raw_intervals):
            j += 1
            end = raw_intervals[j].end
        clip = normalize_clip_length(
            start, end, min_sec, max_sec, target_sec, total_duration
        )
        if clip and interval_has_speech(clip.start, clip.end, speech_segments):
            merged.append(clip)
        i = j + 1

    if not merged:
        log.warning("No possession-boundary clips found; falling back to fixed windows")
        merged = build_fixed_windows(
            speech_segments, total_duration, min_sec, max_sec, target_sec
        )

    deduped: list[SpeechSegment] = []
    last_start = -999.0
    for seg in merged:
        if seg.start - last_start < MIN_CLIP_SPACING_SEC:
            continue
        deduped.append(seg)
        last_start = seg.start

    log.info(
        "Built %d possession clips (%.0f-%.0fs, boundaries=%d)",
        len(deduped),
        min_sec,
        max_sec,
        len(boundaries) - 1,
    )
    return deduped


def build_fixed_windows(
    speech_segments: list[SpeechSegment],
    total_duration: float,
    min_sec: float,
    max_sec: float,
    target_sec: float,
) -> list[SpeechSegment]:
    """Fallback: fixed-length windows centred on speech, if boundary method finds nothing."""
    clips: list[SpeechSegment] = []
    step = target_sec - PRE_ROLL_SEC
    t = 0.0
    while t + min_sec <= total_duration:
        start = t
        end = min(total_duration, t + target_sec)
        if interval_has_speech(start, end, speech_segments):
            clip = normalize_clip_length(
                start, end, min_sec, max_sec, target_sec, total_duration
            )
            if clip:
                clips.append(clip)
        t += step
    return clips


def slice_audio_array(wav: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    i0 = int(start * sr)
    i1 = int(end * sr)
    return wav[i0:i1]


def load_whisper_model(model_size: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    log.info("Loading faster-whisper model: %s", model_size)
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_segment(whisper_model, wav: np.ndarray, sr: int, language: str) -> str:
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        sf.write(str(tmp_path), wav, sr)
        segments, _ = whisper_model.transcribe(
            str(tmp_path),
            language=language,
            task="transcribe",
            vad_filter=False,
            beam_size=5,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()
    finally:
        tmp_path.unlink(missing_ok=True)


def export_video_clip(video_path: Path, output_path: Path, start: float, end: float) -> None:
    duration = end - start
    run_ffmpeg(
        [
            "-ss",
            f"{start:.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        desc="video clip export",
    )


def write_clip_json(
    json_path: Path,
    commentator: str,
    transcript: str,
    start: float,
    end: float,
    source_video: str,
    language: str,
) -> None:
    payload = {
        "commentator": commentator,
        "transcript": transcript,
        "start_sec": round(start, 3),
        "end_sec": round(end, 3),
        "duration_sec": round(end - start, 3),
        "source_video": source_video,
        "language": language,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def process_video(
    video_path: Path,
    commentator: str,
    output_dir: Path,
    whisper_model_size: str = "base.en",
    whisper_device: str = "auto",
    whisper_compute_type: str = "int8",
    language: str = "en",
    min_duration: float = DEFAULT_MIN_CLIP_SEC,
    max_duration: float = DEFAULT_MAX_CLIP_SEC,
    target_duration: float = DEFAULT_TARGET_CLIP_SEC,
    possession_gap: float = POSSESSION_GAP_SEC,
    work_dir: Path | None = None,
) -> list[ClipResult]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = work_dir or output_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    audio_path = work_dir / "audio_16k.wav"
    video_duration = probe_duration(video_path)
    log.info("Video duration: %.1f s", video_duration)
    log.info("Clip target: %.0f-%.0fs (default %.0fs)", min_duration, max_duration, target_duration)

    extract_audio(video_path, audio_path)
    wav, sr = sf.read(str(audio_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    vad_model, get_ts = load_vad_model()
    speech_segments = detect_speech_segments(wav, vad_model, get_ts)
    clips = build_possession_clips(
        speech_segments,
        video_duration,
        min_sec=min_duration,
        max_sec=max_duration,
        target_sec=target_duration,
        min_gap=possession_gap,
    )

    if not clips:
        log.warning("No clips to export")
        return []

    if whisper_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = whisper_device

    compute_type = whisper_compute_type
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"

    whisper_model = load_whisper_model(whisper_model_size, device, compute_type)
    log.info("Transcription language: %s", language)

    results: list[ClipResult] = []
    for idx, seg in enumerate(clips, start=1):
        log.info(
            "Clip %d/%d [%.2f - %.2f s, dur=%.1fs]",
            idx,
            len(clips),
            seg.start,
            seg.end,
            seg.duration,
        )

        seg_wav = slice_audio_array(wav, sr, seg.start, seg.end)
        transcript = transcribe_segment(whisper_model, seg_wav, sr, language)

        base_name = f"{commentator}_{idx:04d}"
        mp4_path = output_dir / f"{base_name}.mp4"
        json_path = output_dir / f"{base_name}.json"

        export_video_clip(video_path, mp4_path, seg.start, seg.end)
        write_clip_json(
            json_path,
            commentator,
            transcript,
            seg.start,
            seg.end,
            video_path.name,
            language,
        )

        log.info("Saved %s", mp4_path.name)
        results.append(ClipResult(start=seg.start, end=seg.end, transcript=transcript))

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Slice video into possession-length clips and transcribe.",
    )
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("commentator", help="Commentator slug (e.g. mike-breen, yang-jian)")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("clips"),
        help="Output directory (default: clips/)",
    )
    parser.add_argument(
        "--whisper-model",
        default="base.en",
        help="faster-whisper model (default: base.en; use 'small' for Chinese)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Whisper device (default: auto)",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="Whisper compute type (default: int8)",
    )
    parser.add_argument(
        "--language",
        default="en",
        choices=["en", "zh"],
        help="Transcription language (default: en)",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=DEFAULT_MIN_CLIP_SEC,
        help="Minimum clip length in seconds (default: 20)",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=DEFAULT_MAX_CLIP_SEC,
        help="Maximum clip length in seconds (default: 30)",
    )
    parser.add_argument(
        "--target-duration",
        type=float,
        default=DEFAULT_TARGET_CLIP_SEC,
        help="Preferred clip length when trimming (default: 25)",
    )
    parser.add_argument(
        "--possession-gap",
        type=float,
        default=POSSESSION_GAP_SEC,
        help="Min commentator pause (s) to treat as dead ball (default: 1.15)",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep intermediate audio in output/_work/",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        log.error("FFmpeg is required but not found in PATH.")
        return 1

    if args.min_duration > args.max_duration:
        log.error("--min-duration must be <= --max-duration")
        return 1

    try:
        results = process_video(
            video_path=args.video.resolve(),
            commentator=args.commentator,
            output_dir=args.output_dir.resolve(),
            whisper_model_size=args.whisper_model,
            whisper_device=args.device,
            whisper_compute_type=args.compute_type,
            language=args.language,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            target_duration=args.target_duration,
            possession_gap=args.possession_gap,
        )
    except Exception as exc:
        log.error("Processing failed: %s", exc)
        return 1

    log.info("Done. Generated %d clip(s) in %s", len(results), args.output_dir)
    if not args.keep_work:
        work_dir = args.output_dir.resolve() / "_work"
        if work_dir.exists():
            for f in work_dir.iterdir():
                f.unlink(missing_ok=True)
            work_dir.rmdir()

    return 0


if __name__ == "__main__":
    sys.exit(main())
