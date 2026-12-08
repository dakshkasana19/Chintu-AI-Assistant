from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import tomli


ROOT = Path(__file__).resolve().parent.parent
VOSK_MODEL_NAME = "vosk-model-small-en-in-0.4"
ASR_MODEL_SIZES = (
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large-v3",
)


@dataclass
class AssistantConfig:
    """Default runtime configuration for the Chintu assistant."""

    wake_words: list[str] = field(
        default_factory=lambda: [
            "chintu",
            "hey chintu",
            "ok chintu",
            "chinto",
            "chintoo",
        ]
    )
    exit_phrases: list[str] = field(
        default_factory=lambda: [
            "exit",
            "sleep",
            "go to sleep",
            "goodbye",
            "stop listening",
        ]
    )
    app_aliases: dict[str, str] = field(default_factory=dict)
    sample_rate_hz: int = 16000
    frame_size_ms: int = 30
    vad_preroll_ms: int = 300
    vad_start_speech_ms: int = 90
    vad_end_silence_ms: int = 700
    max_utterance_seconds: int = 15
    silero_threshold: float = 0.5
    webrtc_aggressiveness: int = 2
    audio_recovery_seconds: float = 1.0
    wake_confirm_window_seconds: float = 2.0
    wake_sensitivity: float = 0.5
    wake_cooldown_seconds: float = 2.0
    asr_model_size: str = "base"
    asr_no_speech_threshold: float = 0.6
    asr_log_prob_threshold: float = -1.0
    asr_compression_ratio_threshold: float = 2.4
    tts_enabled: bool = True
    tts_engine: str = "auto"
    tts_piper_model: str = "en_US-lessac-medium.onnx"
    tts_voice_id: str = ""
    tts_rate: int = 175
    tts_volume: float = 1.0
    rag_enabled: bool = True
    rag_max_results: int = 4
    rag_timeout_seconds: float = 6.0
    rag_min_confidence: float = 0.25
    llm_enabled: bool = True
    llm_model: str = "qwen2.5:3b"
    llm_base_url: str = "http://127.0.0.1:11434"
    llm_timeout_seconds: float = 30.0
    logging_level: str = "INFO"
    log_dir: str = "logs"
    model_dir: str = "models"

    @property
    def log_path(self) -> Path:
        return ROOT / self.log_dir

    @property
    def model_path(self) -> Path:
        return ROOT / self.model_dir


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> AssistantConfig:
    """Load configuration from config.toml with sane defaults as a fallback."""

    config_file = Path(config_path) if config_path else ROOT / "config.toml"
    defaults = {
        "assistant": {
            "wake_words": [
                "chintu",
                "hey chintu",
                "ok chintu",
                "chinto",
                "chintoo",
            ],
            "exit_phrases": [
                "exit",
                "sleep",
                "go to sleep",
                "goodbye",
                "stop listening",
            ],
            "app_aliases": {},
            "sample_rate_hz": 16000,
            "frame_size_ms": 30,
            "vad_preroll_ms": 300,
            "vad_start_speech_ms": 90,
            "vad_end_silence_ms": 700,
            "max_utterance_seconds": 15,
            "silero_threshold": 0.5,
            "webrtc_aggressiveness": 2,
            "audio_recovery_seconds": 1.0,
            "wake_confirm_window_seconds": 2.0,
            "wake_sensitivity": 0.5,
            "wake_cooldown_seconds": 2.0,
            "asr_model_size": "base",
            "asr_no_speech_threshold": 0.6,
            "asr_log_prob_threshold": -1.0,
            "asr_compression_ratio_threshold": 2.4,
            "tts_enabled": True,
            "tts_engine": "auto",
            "tts_piper_model": "en_US-lessac-medium.onnx",
            "tts_voice_id": "",
            "tts_rate": 175,
            "tts_volume": 1.0,
            "rag_enabled": True,
            "rag_max_results": 4,
            "rag_timeout_seconds": 6.0,
            "rag_min_confidence": 0.25,
            "llm_enabled": True,
            "llm_model": "qwen2.5:3b",
            "llm_base_url": "http://127.0.0.1:11434",
            "llm_timeout_seconds": 30.0,
            "logging_level": "INFO",
            "log_dir": "logs",
            "model_dir": "models",
        }
    }

    data = defaults
    if config_file.exists():
        with config_file.open("rb") as fh:
            try:
                parsed = tomli.load(fh)
            except tomli.TOMLDecodeError as exc:
                raise ValueError(f"Invalid TOML configuration in {config_file}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Configuration root in {config_file} must be a TOML table")
        data = _deep_merge(defaults, parsed)

    assistant = data.get("assistant", {})
    if not isinstance(assistant, dict):
        raise ValueError(f"'assistant' in {config_file} must be a TOML table")

    def boolean_setting(name: str) -> bool:
        value = assistant.get(name, defaults["assistant"][name])
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean in {config_file}")
        return value

    logging_level = str(assistant.get("logging_level", defaults["assistant"]["logging_level"])).upper()
    if not isinstance(getattr(logging, logging_level, None), int):
        raise ValueError(f"Unsupported logging_level {logging_level!r} in {config_file}")

    config = AssistantConfig(
        wake_words=assistant.get("wake_words", defaults["assistant"]["wake_words"]),
        exit_phrases=assistant.get("exit_phrases", defaults["assistant"]["exit_phrases"]),
        app_aliases=assistant.get("app_aliases", defaults["assistant"]["app_aliases"]),
        sample_rate_hz=int(assistant.get("sample_rate_hz", defaults["assistant"]["sample_rate_hz"])),
        frame_size_ms=int(assistant.get("frame_size_ms", defaults["assistant"]["frame_size_ms"])),
        vad_preroll_ms=int(assistant.get("vad_preroll_ms", defaults["assistant"]["vad_preroll_ms"])),
        vad_start_speech_ms=int(
            assistant.get("vad_start_speech_ms", defaults["assistant"]["vad_start_speech_ms"])
        ),
        vad_end_silence_ms=int(
            assistant.get("vad_end_silence_ms", defaults["assistant"]["vad_end_silence_ms"])
        ),
        max_utterance_seconds=int(
            assistant.get("max_utterance_seconds", defaults["assistant"]["max_utterance_seconds"])
        ),
        silero_threshold=float(
            assistant.get("silero_threshold", defaults["assistant"]["silero_threshold"])
        ),
        webrtc_aggressiveness=int(
            assistant.get(
                "webrtc_aggressiveness",
                defaults["assistant"]["webrtc_aggressiveness"],
            )
        ),
        audio_recovery_seconds=float(
            assistant.get(
                "audio_recovery_seconds",
                defaults["assistant"]["audio_recovery_seconds"],
            )
        ),
        wake_confirm_window_seconds=float(
            assistant.get(
                "wake_confirm_window_seconds",
                defaults["assistant"]["wake_confirm_window_seconds"],
            )
        ),
        wake_sensitivity=float(
            assistant.get("wake_sensitivity", defaults["assistant"]["wake_sensitivity"])
        ),
        wake_cooldown_seconds=float(
            assistant.get(
                "wake_cooldown_seconds",
                defaults["assistant"]["wake_cooldown_seconds"],
            )
        ),
        asr_model_size=str(
            assistant.get("asr_model_size", defaults["assistant"]["asr_model_size"])
        ),
        asr_no_speech_threshold=float(
            assistant.get(
                "asr_no_speech_threshold",
                defaults["assistant"]["asr_no_speech_threshold"],
            )
        ),
        asr_log_prob_threshold=float(
            assistant.get(
                "asr_log_prob_threshold",
                defaults["assistant"]["asr_log_prob_threshold"],
            )
        ),
        asr_compression_ratio_threshold=float(
            assistant.get(
                "asr_compression_ratio_threshold",
                defaults["assistant"]["asr_compression_ratio_threshold"],
            )
        ),
        tts_enabled=boolean_setting("tts_enabled"),
        tts_engine=str(
            assistant.get("tts_engine", defaults["assistant"]["tts_engine"])
        ).lower(),
        tts_piper_model=str(
            assistant.get("tts_piper_model", defaults["assistant"]["tts_piper_model"])
        ),
        tts_voice_id=str(
            assistant.get("tts_voice_id", defaults["assistant"]["tts_voice_id"])
        ),
        tts_rate=int(
            assistant.get("tts_rate", defaults["assistant"]["tts_rate"])
        ),
        tts_volume=float(
            assistant.get("tts_volume", defaults["assistant"]["tts_volume"])
        ),
        rag_enabled=boolean_setting("rag_enabled"),
        rag_max_results=int(
            assistant.get("rag_max_results", defaults["assistant"]["rag_max_results"])
        ),
        rag_timeout_seconds=float(
            assistant.get("rag_timeout_seconds", defaults["assistant"]["rag_timeout_seconds"])
        ),
        rag_min_confidence=float(
            assistant.get("rag_min_confidence", defaults["assistant"]["rag_min_confidence"])
        ),
        llm_enabled=boolean_setting("llm_enabled"),
        llm_model=str(assistant.get("llm_model", defaults["assistant"]["llm_model"])).strip(),
        llm_base_url=str(
            assistant.get("llm_base_url", defaults["assistant"]["llm_base_url"])
        ).rstrip("/"),
        llm_timeout_seconds=float(
            assistant.get("llm_timeout_seconds", defaults["assistant"]["llm_timeout_seconds"])
        ),
        logging_level=logging_level,
        log_dir=str(assistant.get("log_dir", defaults["assistant"]["log_dir"])),
        model_dir=str(assistant.get("model_dir", defaults["assistant"]["model_dir"])),
    )
    if config.sample_rate_hz != 16000:
        raise ValueError("Phase 1 audio capture currently requires sample_rate_hz = 16000")
    if config.frame_size_ms not in {10, 20, 30}:
        raise ValueError("frame_size_ms must be 10, 20, or 30 for the VAD backends")
    if min(
        config.vad_preroll_ms,
        config.vad_start_speech_ms,
        config.vad_end_silence_ms,
        config.max_utterance_seconds,
    ) <= 0:
        raise ValueError("VAD durations and max_utterance_seconds must be positive")
    if not 0.0 < config.silero_threshold < 1.0:
        raise ValueError("silero_threshold must be between 0 and 1")
    if not 0 <= config.webrtc_aggressiveness <= 3:
        raise ValueError("webrtc_aggressiveness must be between 0 and 3")
    if config.audio_recovery_seconds <= 0:
        raise ValueError("audio_recovery_seconds must be positive")
    if config.wake_confirm_window_seconds <= 0:
        raise ValueError("wake_confirm_window_seconds must be positive")
    if not 0.0 <= config.wake_sensitivity <= 1.0:
        raise ValueError("wake_sensitivity must be between 0 and 1")
    if config.wake_cooldown_seconds < 0:
        raise ValueError("wake_cooldown_seconds must not be negative")
    if config.asr_model_size not in ASR_MODEL_SIZES:
        raise ValueError(
            f"Unsupported asr_model_size {config.asr_model_size!r}; "
            f"choose one of {', '.join(ASR_MODEL_SIZES)}"
        )
    if not isinstance(config.app_aliases, dict) or not all(
        isinstance(alias, str)
        and alias.strip()
        and isinstance(target, str)
        and target.strip()
        for alias, target in config.app_aliases.items()
    ):
        raise ValueError("app_aliases must map non-empty names to non-empty app targets")
    config.app_aliases = {
        alias.strip(): target.strip()
        for alias, target in config.app_aliases.items()
    }
    if not math.isfinite(config.asr_no_speech_threshold) or not (
        0.0 <= config.asr_no_speech_threshold <= 1.0
    ):
        raise ValueError("asr_no_speech_threshold must be between 0 and 1")
    if not math.isfinite(config.asr_log_prob_threshold):
        raise ValueError("asr_log_prob_threshold must be finite")
    if not math.isfinite(config.asr_compression_ratio_threshold) or (
        config.asr_compression_ratio_threshold <= 0.0
    ):
        raise ValueError("asr_compression_ratio_threshold must be positive")
    if config.tts_engine not in {"auto", "piper", "pyttsx3"}:
        raise ValueError(
            f"Unsupported tts_engine {config.tts_engine!r}; choose 'auto', 'piper', or 'pyttsx3'"
        )
    if not (50 <= config.tts_rate <= 400):
        raise ValueError("tts_rate must be between 50 and 400")
    if not math.isfinite(config.tts_volume) or not (0.0 <= config.tts_volume <= 1.0):
        raise ValueError("tts_volume must be between 0.0 and 1.0")
    if config.rag_max_results <= 0:
        raise ValueError("rag_max_results must be positive")
    if not math.isfinite(config.rag_timeout_seconds) or config.rag_timeout_seconds <= 0.0:
        raise ValueError("rag_timeout_seconds must be finite and positive")
    if not math.isfinite(config.rag_min_confidence) or not (0.0 <= config.rag_min_confidence <= 1.0):
        raise ValueError("rag_min_confidence must be between 0.0 and 1.0")
    if not config.llm_model:
        raise ValueError("llm_model must not be empty")
    llm_url = urlsplit(config.llm_base_url)
    if (
        llm_url.scheme != "http"
        or llm_url.hostname not in {"localhost", "127.0.0.1", "::1"}
        or llm_url.username is not None
        or llm_url.password is not None
        or llm_url.path not in {"", "/"}
        or llm_url.query
        or llm_url.fragment
    ):
        raise ValueError("llm_base_url must be a plain HTTP loopback address")
    if not math.isfinite(config.llm_timeout_seconds) or config.llm_timeout_seconds <= 0.0:
        raise ValueError("llm_timeout_seconds must be finite and positive")
    return config
