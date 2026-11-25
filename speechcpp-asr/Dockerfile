# Wyoming-STT-Shim vor dem speech.cpp-Server (Qwen3-ASR): sammelt das Audio
# einer Äußerung als WAV und schickt es an /v1/audio/transcriptions
FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir wyoming==1.11.0 httpx==0.28.1 onnxruntime==1.23.2 numpy==2.3.5 aiohttp==3.13.2

COPY speechcpp_asr_wrapper.py speechcpp_asr_handler.py speculate.py silero_vad.onnx \
     smart-turn-v3.2-cpu.onnx whisper_mel_80x201.npy ./

EXPOSE 10309
ENTRYPOINT ["python3", "speechcpp_asr_wrapper.py"]
