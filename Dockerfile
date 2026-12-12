# Imagem do worker RunPod Serverless: Whisper large-v3 + separação de oradores (pyannote).
# O Whisper vai DENTRO da imagem (é público). O modelo de oradores é descarregado no arranque
# com o teu token (variável de ambiente HF_TOKEN no RunPod), por isso o token nunca fica na imagem.
FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Versões fixas (as do Kaggle). O torch fica preso à versão da imagem para o pip não o trocar
# por outro com CUDA diferente; o torchcodec 0.7 é o que corresponde ao torch 2.8.
RUN pip install "torch==2.8.0" "torchaudio==2.8.0" "torchcodec==0.7.0" \
    faster-whisper==1.2.1 ctranslate2==4.8.5 pyannote.audio==4.0.7 runpod requests

# O faster-whisper (ctranslate2) precisa de encontrar as bibliotecas CUDA/cuDNN que vêm com o torch
RUN python - <<'PY'
import glob, os, site
dirs = []
for sp in site.getsitepackages():
    dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
open("/etc/ld.so.conf.d/nvidia-pip.conf", "w").write("\n".join(dirs) + "\n")
print("bibliotecas CUDA:", len(dirs), "pastas")
PY
RUN ldconfig

# Whisper large-v3-turbo (padrão, mais rápido) e large-v3 (mais rigoroso) dentro da imagem
RUN python -c "from faster_whisper import download_model as d; d('large-v3-turbo', output_dir='/models/large-v3-turbo'); d('large-v3', output_dir='/models/large-v3')"
ENV WHISPER_DIR=/models

WORKDIR /app
COPY handler.py /app/handler.py
CMD ["python", "-u", "/app/handler.py"]
