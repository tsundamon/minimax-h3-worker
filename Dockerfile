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

# 5. MiniMax H3 ベースモデル・テキストエンコーダ・Video VAE のダウンロード（実在URL確定版）
RUN curl -fSL -o /comfyui/models/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors?download=true" && \
    curl -fSL -o /comfyui/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors?download=true" && \
    curl -fSL -o /comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors?download=true"

# 6. Turbo（8ステップ高速化）LoRA のダウンロード（実在URL確定版）
RUN curl -fSL -o /comfyui/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors?download=true"

# 7. 指定された Civitai MiniMax H3 用 LoRA 12本の一括ダウンロード
RUN TOKEN="c879d68b49e0b217aee0cf61001d03e0" && \
    curl -fSL -o /comfyui/models/loras/01_DR34ML4Y_All-In-One_NSFW_P1.safetensors "https://civitai.com/api/download/models/3405852?fileId=3297235&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/02_MiniMax_H3_NSFW_Unlocked_V3.safetensors "https://civitai.com/api/download/models/3446226?fileId=3345243&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/03_F4C3SPL4SH_Cumshot_v1.safetensors "https://civitai.com/api/download/models/3334780?fileId=3316861&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/04_HMCumshot_V2.safetensors "https://civitai.com/api/download/models/3441237?fileId=3339252&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/05_Epic_Cumshots_H3_ALPHA.safetensors "https://civitai.com/api/download/models/3202064?fileId=3083352&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/06_Minimax_Cumshot_v1.safetensors "https://civitai.com/api/download/models/3290361?fileId=3174815&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/07_Deepthroat_Face_Fuck_v01.safetensors "https://civitai.com/api/download/models/3374369?fileId=3262606&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/08_Darings_Deepthroat_FL2VA_v02.safetensors "https://civitai.com/api/download/models/3226989?fileId=3109184&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/09_H3_Throat_Time_v2.safetensors "https://civitai.com/api/download/models/3399886?fileId=3290337&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/10_Messy_Blowjob_H3_v1.safetensors "https://civitai.com/api/download/models/3399472?fileId=3289886&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/11_H3_VBVR_Pro.safetensors "https://civitai.com/api/download/models/3306139?fileId=3191174&token=${TOKEN}" && \
    curl -fSL -o /comfyui/models/loras/12_Better_Titfuck_v095.safetensors "https://civitai.com/api/download/models/3264280?fileId=3147835&token=${TOKEN}"

# 8. ハンドラーとワークフローのコピー
COPY handler.py /handler.py
COPY workflow_minimax_h3.json /workflow_minimax_h3.json

CMD ["python", "-u", "/handler.py"]
