"""The voice: who hears, who speaks, at what rate, in what order. A change here is audible.

These values are what the live calls were tuned on. A failure means the voice pipeline changed;
change this file only when that is the purpose of the change.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

from claire.config import Settings
from claire.runtime import pipeline
from claire.runtime.nova_id import CALLER_SAMPLE_RATE, NovaCapture, build_nova_service
from claire.runtime.pipeline import build_runtime

VOICE = "voice-id-from-env"


@pytest_asyncio.fixture
async def runtime(monkeypatch: pytest.MonkeyPatch):
    built: dict[str, object] = {}
    real = pipeline.PipelineWorker

    def worker(line, **kwargs):
        built.update(line=line, **kwargs)
        return real(line, **kwargs)

    monkeypatch.setattr(pipeline, "PipelineWorker", worker)
    settings = Settings(
        _env_file=None,
        twilio_account_sid="AC1",
        twilio_auth_token="t",
        deepgram_api_key="d",
        google_api_key="g",
        cartesia_api_key="c",
        cartesia_voice_id=VOICE,
    )
    made = build_runtime(MagicMock(), "CA1", "MZ1", settings)
    return made, built


@pytest.mark.asyncio
async def test_services_and_voice(runtime) -> None:
    made, _built = runtime
    assert type(made.transport) is FastAPIWebsocketTransport
    assert type(made.stt) is DeepgramFluxSTTService
    assert (
        type(made.llm) is GoogleLLMService
        and made.llm._settings.model == Settings(_env_file=None).google_model
    )
    assert type(made.tts) is CartesiaTTSService
    assert made.tts._settings.voice == VOICE
    # Only the voice is set: speed, emotion and model stay Cartesia's own defaults.
    plain = CartesiaTTSService(
        api_key="c", settings=CartesiaTTSService.Settings(voice=VOICE)
    )._settings
    assert made.tts._settings == plain


@pytest.mark.asyncio
async def test_sample_rates_and_side_recognizer(runtime) -> None:
    _made, built = runtime
    params = built["params"]
    assert params.audio_in_sample_rate == params.audio_out_sample_rate == 8000
    assert CALLER_SAMPLE_RATE == 8000
    nova = build_nova_service("d")
    assert isinstance(nova, NovaCapture) and nova._settings.model == "nova-3-general"


@pytest.mark.asyncio
async def test_flux_owns_the_turns_and_the_caller_can_interrupt(runtime) -> None:
    made, _built = runtime
    assert made.stt._settings.eot_threshold == pipeline.PATIENT_EOT == 0.85
    strategies = made.aggregators.user()._params.user_turn_strategies
    assert isinstance(strategies, ExternalUserTurnStrategies)
    assert strategies.enable_interruptions is True


@pytest.mark.asyncio
async def test_nothing_new_sits_between_the_voice_and_the_caller(runtime) -> None:
    _made, built = runtime
    names = [type(p).__name__ for p in built["line"].processors]
    names = [n for n in names if n not in ("PipelineSource", "PipelineSink")]
    assert names == [
        "FastAPIWebsocketInputTransport",
        "NovaIdTap",
        "DeepgramFluxSTTService",
        "NovaFinalizeGate",
        "IdFastPath",
        "VoiceTrace",
        "LLMUserAggregator",
        "FastPathGate",
        "LlmTrace",
        "GoogleLLMService",
        "CaptureSpeechGate",
        "CartesiaTTSService",
        "TurnLatency",
        "FastAPIWebsocketOutputTransport",
        "LLMAssistantAggregator",
    ]
