ONNX TTS voices
================
Each voice is a pair of files:
  <voice>.onnx       - the VITS graph consumed by onnxruntime
  <voice>.onnx.json  - phoneme id map, sample rate, speaker id map

Downloaded with scripts/download_models.py from the public
rhasspy/piper-voices repository (MIT-licensed models).
