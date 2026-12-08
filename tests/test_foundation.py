from __future__ import annotations

from pathlib import Path

import pytest

from chintu.config import AssistantConfig, load_config
from chintu.state import AssistantState, StateMachine


def test_config_defaults_when_file_is_missing(tmp_path: Path) -> None:
    config = load_config(tmp_path / "missing.toml")

    assert isinstance(config, AssistantConfig)
    assert config.sample_rate_hz == 16000
    assert config.frame_size_ms == 30
    assert config.vad_preroll_ms == 300
    assert config.vad_start_speech_ms == 90
    assert config.vad_end_silence_ms == 700
    assert config.silero_threshold == 0.5
    assert config.wake_sensitivity == 0.5
    assert config.wake_cooldown_seconds == 2.0
    assert config.asr_model_size == "base"
    assert config.asr_no_speech_threshold == 0.6
    assert config.asr_log_prob_threshold == -1.0
    assert config.asr_compression_ratio_threshold == 2.4
    assert config.llm_enabled
    assert config.llm_model == "qwen2.5:3b"
    assert config.llm_base_url == "http://127.0.0.1:11434"
    assert config.logging_level == "INFO"


def test_config_loads_values_from_toml(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[assistant]\nsample_rate_hz = 16000\nvad_end_silence_ms = 500\nlogging_level = "DEBUG"\n',
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.sample_rate_hz == 16000
    assert config.logging_level == "DEBUG"
    assert config.frame_size_ms == 30
    assert config.vad_end_silence_ms == 500


def test_config_rejects_invalid_wake_sensitivity(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("[assistant]\nwake_sensitivity = 1.5\n", encoding="utf-8")

    with pytest.raises(ValueError, match="wake_sensitivity must be between 0 and 1"):
        load_config(config_path)


def test_config_rejects_non_finite_rag_timeout(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("[assistant]\nrag_timeout_seconds = nan\n", encoding="utf-8")

    with pytest.raises(ValueError, match="rag_timeout_seconds must be finite and positive"):
        load_config(config_path)


@pytest.mark.parametrize("setting", ["tts_enabled", "rag_enabled", "llm_enabled"])
def test_config_rejects_non_boolean_feature_switches(
    tmp_path: Path,
    setting: str,
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(f'[assistant]\n{setting} = "false"\n', encoding="utf-8")

    with pytest.raises(ValueError, match=f"{setting} must be a boolean"):
        load_config(config_path)


def test_config_rejects_non_loopback_llm_url(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[assistant]\nllm_base_url = "https://example.com"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="llm_base_url must be a plain HTTP loopback address"):
        load_config(config_path)


def test_config_loads_wake_sensitivity_and_cooldown(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "[assistant]\nwake_sensitivity = 0.8\nwake_cooldown_seconds = 4.5\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.wake_sensitivity == 0.8
    assert config.wake_cooldown_seconds == 4.5


def test_config_loads_nested_app_aliases(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[assistant]\n'
        'wake_sensitivity = 0.6\n'
        '[assistant.app_aliases]\n'
        'editor = "Visual Studio Code"\n',
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.wake_sensitivity == 0.6
    assert config.app_aliases == {"editor": "Visual Studio Code"}


def test_config_rejects_invalid_app_aliases(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[assistant.app_aliases]\neditor = 42\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="app_aliases must map"):
        load_config(config_path)


def test_config_reports_invalid_toml(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("[assistant\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid TOML configuration"):
        load_config(config_path)


def test_config_rejects_invalid_logging_level(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text('[assistant]\nlogging_level = "LOUD"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported logging_level"):
        load_config(config_path)


def test_state_machine_enforces_lifecycle_transitions() -> None:
    machine = StateMachine()

    assert machine.transition(AssistantState.WAKE_CONFIRM) is AssistantState.WAKE_CONFIRM
    assert machine.transition(AssistantState.LISTENING) is AssistantState.LISTENING
    assert machine.transition(AssistantState.PROCESSING) is AssistantState.PROCESSING
    assert machine.transition(AssistantState.SPEAKING) is AssistantState.SPEAKING
    assert machine.transition(AssistantState.LISTENING) is AssistantState.LISTENING

    with pytest.raises(ValueError, match="Invalid assistant state transition"):
        machine.transition(AssistantState.WAKE_CONFIRM)


def test_runtime_ui_startup_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from chintu.ui import ChintuCoreUI, UIBridge
    from chintu_assistant import ChintuRuntime

    monkeypatch.setattr(ChintuRuntime, "_audio_loop", lambda self: None)
    app = QApplication.instance() or QApplication([])
    bridge = UIBridge()
    window = ChintuCoreUI(bridge)
    runtime = ChintuRuntime(bridge)

    runtime.start()
    app.processEvents()
    assert not window.isVisible()
    assert window.status_text == "STANDBY"

    runtime.stop()
    app.processEvents()
    assert not window.isVisible()
    assert runtime.state.state is AssistantState.SLEEPING
    window.close()
    app.processEvents()


def test_ui_stays_in_standby_until_wake_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from chintu.ui import ChintuCoreUI, UIBridge

    app = QApplication.instance() or QApplication([])
    bridge = UIBridge()
    window = ChintuCoreUI(bridge)
    app.processEvents()
    assert not window.isVisible()

    bridge.status_changed.emit("Standby - say Chintu")
    app.processEvents()
    assert window.status_text == "STANDBY - SAY CHINTU"
    assert window.amp_mult == 1.2

    bridge.visibility_changed.emit(True)
    app.processEvents()
    assert window.isVisible()
    bridge.status_changed.emit("Listening - wake word confirmed")
    app.processEvents()
    assert window.status_text == "LISTENING - WAKE WORD CONFIRMED"
    assert window.amp_mult == 3.6

    window.close()
    app.processEvents()


def test_ui_keeps_approved_yellow_dashes_and_clockwise_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    from PyQt6.QtWidgets import QApplication

    from chintu.ui import ChintuCoreUI, UIBridge

    app = QApplication.instance() or QApplication([])
    window = ChintuCoreUI(UIBridge())
    window.show()
    app.processEvents()
    window.timer.stop()
    window.angle = 90.0

    window.update_animation()

    assert window.COLOR.name().upper() == "#FFE550"
    assert window.NUM_DASHES == 16
    assert window.angle == pytest.approx(91.2)
    window.close()
    app.processEvents()
