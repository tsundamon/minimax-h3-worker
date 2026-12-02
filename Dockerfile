# CUDA 12.4 + PyTorch 2.4+ 対応ベースイメージ
FROM runpod/worker-comfyui:3.6.0-base

WORKDIR /comfyui

# 1. ComfyUI本体を最新化（MiniMax H3ノード対応のため）
RUN git pull origin master && \
    pip install --no-cache-dir -r requirements.txt

# 2. 高速化用カスタムノード（SageAttention / TeaCache等）の導入
RUN cd custom_nodes && \
    git clone https://github.com/kijai/ComfyUI-KJNodes.git && \
    pip install --no-cache-dir -r ComfyUI-KJNodes/requirements.txt

# 3. モデルの配置ディレクトリ作成
RUN mkdir -p models/diffusion_models models/text_encoders models/vae models/audio_encoders

# 4. MiniMax H3 量子化モデル・テキストエンコーダ・VAEのダウンロード
# ※実際のHuggingFaceリポジトリの正式ファイル名に合わせてURLを指定します
RUN wget -q -O models/diffusion_models/minimax_h3_i2v_fp8.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3_repackaged/resolve/main/split_files/diffusion_models/minimax_h3_i2v_fp8.safetensors" && \
    wget -q -O models/text_encoders/t5xxl_fp8_e4m3fn.safetensors \
    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" && \
    wget -q -O models/vae/minimax_h3_vae.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3_repackaged/resolve/main/split_files/vae/minimax_h3_vae.safetensors"

# 5. ハンドラーとワークフローのコピー
COPY handler.py /handler.py
COPY workflow_minimax_h3.json /workflow_minimax_h3.json

CMD ["python", "-u", "/handler.py"]
