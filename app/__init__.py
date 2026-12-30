"""Swari - a small text-to-speech and voice-cloning service built on FastAPI.

The package is organised around a pluggable *engine* concept:

* ``app.engines.onnx_tts``  - real neural TTS via ONNX Runtime (VITS family)
* ``app.engines.espeak``    - offline system synthesiser (espeak-ng / pyttsx3)
* ``app.engines.fallback``  - dependency-free formant synthesiser (always works)

The API layer in :mod:`app.main` never talks to a concrete engine directly; it
goes through the registry in :mod:`app.engines`, so adding a new backend means
dropping in one file and registering it.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
