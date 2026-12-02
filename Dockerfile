# RunPod公式の安定版 PyTorch + CUDA 12.4 ベースイメージを使用
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /

# 1. システムパッケージ（ffmpeg等）のインストール
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget ffmpeg libgl1-mesa-glx libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# 2. ComfyUI 本体の取得と依存パッケージのインストール
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /comfyui && \
    cd /comfyui && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir runpod requests

# 3. 動画書き出し用（VHS）および高速化カスタムノードの導入
RUN cd /comfyui/custom_nodes && \
    git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    pip install --no-cache-dir -r ComfyUI-VideoHelperSuite/requirements.txt && \
    git clone https://github.com/kijai/ComfyUI-KJNodes.git && \
    pip install --no-cache-dir -r ComfyUI-KJNodes/requirements.txt

# 4. モデルの配置ディレクトリ作成
RUN mkdir -p /comfyui/models/diffusion_models /comfyui/models/text_encoders /comfyui/models/vae

# 5. MiniMax H3 量子化モデル・テキストエンコーダ・VAEのダウンロード
RUN wget -q -O /comfyui/models/diffusion_models/minimax_h3_i2v_fp8.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3_repackaged/resolve/main/split_files/diffusion_models/minimax_h3_i2v_fp8.safetensors" && \
    wget -q -O /comfyui/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" && \
    wget -q -O /comfyui/models/vae/minimax_h3_vae.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3_repackaged/resolve/main/split_files/vae/minimax_h3_vae.safetensors"

# 6. ハンドラーとワークフローのコピー
COPY handler.py /handler.py
COPY workflow_minimax_h3.json /workflow_minimax_h3.json

CMD ["python", "-u", "/handler.py"]
