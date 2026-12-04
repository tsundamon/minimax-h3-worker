FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /

# 1. システムパッケージと CA証明書の更新
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates ffmpeg libgl1-mesa-glx libglib2.0-0 && \
    update-ca-certificates && \
    rm -rf /var/lib/apt/lists/*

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
RUN mkdir -p /comfyui/models/diffusion_models /comfyui/models/text_encoders /comfyui/models/vae /comfyui/models/loras

# 5. MiniMax H3 ベースモデル・テキストエンコーダ・Video VAE のダウンロード
RUN curl -fSL -o /comfyui/models/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors?download=true" && \
    curl -fSL -o /comfyui/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors?download=true" && \
    curl -fSL -o /comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors?download=true"

# 6. Turbo（8ステップ高速化）LoRA のダウンロード
RUN curl -fSL -o /comfyui/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors?download=true"

# 7. ハンドラーとワークフローのコピー（Civitai LoRA 12本は handler.py 起動時に自動取得）
COPY handler.py /handler.py
COPY workflow_minimax_h3.json /workflow_minimax_h3.json

CMD ["python", "-u", "/handler.py"]
