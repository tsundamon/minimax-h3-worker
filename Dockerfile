FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /

# 1. システムパッケージと CA証明書の更新
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates ffmpeg libgl1-mesa-glx libglib2.0-0 && \
    update-ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# 2. PyTorch アップグレードと ComfyUI 本体のインストール
RUN pip install --no-cache-dir --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 && \
    git clone https://github.com/comfyanonymous/ComfyUI.git /comfyui && \
    cd /comfyui && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir runpod requests huggingface_hub

# 2.5 comfy_kitchen 配下の「全Pythonファイル」の list[int] を一括置換し、ビルド中に起動テストを完了させる
RUN python -c "import site, pathlib; \
[p.write_text('from typing import Sequence\n' + p.read_text().replace('list[int]', 'Sequence[int]')) \
 for sp in site.getsitepackages() \
 for p in (pathlib.Path(sp)/'comfy_kitchen').rglob('*.py') if p.exists() and 'list[int]' in p.read_text()]; \
import comfy_kitchen; print('comfy_kitchen imported and verified successfully!')"

# 3. 動画書き出し用（VHS）および補助ノードの導入
RUN cd /comfyui/custom_nodes && \
    git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    pip install --no-cache-dir -r ComfyUI-VideoHelperSuite/requirements.txt && \
    git clone https://github.com/kijai/ComfyUI-KJNodes.git && \
    pip install --no-cache-dir -r ComfyUI-KJNodes/requirements.txt

# 4. モデルの配置ディレクトリ作成
RUN mkdir -p /comfyui/models/diffusion_models /comfyui/models/text_encoders /comfyui/models/vae /comfyui/models/loras

# 5. 実在する Comfy-Org リポジトリからテキストエンコーダをダウンロード
RUN curl -fSL -o /comfyui/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"

# 6. ハンドラーとワークフローのコピー
COPY handler.py /handler.py
COPY workflow_minimax_h3.json /workflow_minimax_h3.json

CMD ["python", "-u", "/handler.py"]

