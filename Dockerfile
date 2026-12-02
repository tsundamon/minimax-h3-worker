FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /

# 1. システムパッケージと CA証明書の更新
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates ffmpeg libgl1-mesa-glx libglib2.0-0 && \
    update-ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# キャッシュをリセットして PyTorch を 2.6+ へ確実にアップグレード
ARG CACHEBUST=20261203
RUN pip uninstall -y torch torchvision torchaudio && \
    pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 && \
    python -c "import torch; print('PyTorch version:', torch.__version__)"

# 2. ComfyUI 本体の取得と依存パッケージのインストール
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /comfyui && \
    cd /comfyui && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir runpod requests huggingface_hub

# 3. 動画書き出し用（VHS）および補助ノードの導入
RUN cd /comfyui/custom_nodes && \
    git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    pip install --no-cache-dir -r ComfyUI-VideoHelperSuite/requirements.txt && \
    git clone https://github.com/kijai/ComfyUI-KJNodes.git && \
    pip install --no-cache-dir -r ComfyUI-KJNodes/requirements.txt

# 4. モデルの配置ディレクトリ作成
RUN mkdir -p /comfyui/models/diffusion_models /comfyui/models/text_encoders /comfyui/models/vae

# 5. 実在する Comfy-Org リポジトリからテキストエンコーダをダウンロード
RUN curl -fSL -o /comfyui/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"

# 6. ハンドラーとワークフローのコピー
COPY handler.py /handler.py
COPY workflow_minimax_h3.json /workflow_minimax_h3.json

CMD ["python", "-u", "/handler.py"]
