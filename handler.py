import os
import json
import time
import uuid
import base64
import urllib.request
import urllib.error
import subprocess
from concurrent.futures import ThreadPoolExecutor
import runpod

COMFY_HOST = "127.0.0.1:8188"
INPUT_DIR = "/comfyui/input"
OUTPUT_DIR = "/comfyui/output"
DIFFUSION_DIR = "/comfyui/models/diffusion_models"
TEXT_ENC_DIR = "/comfyui/models/text_encoders"
VAE_DIR = "/comfyui/models/vae"
LORA_DIR = "/comfyui/models/loras"
WORKFLOW_PATH = "/workflow_minimax_h3.json"
COMFY_LOG = "/tmp/comfyui_boot.log"

for d in [INPUT_DIR, OUTPUT_DIR, DIFFUSION_DIR, TEXT_ENC_DIR, VAE_DIR, LORA_DIR]:
    os.makedirs(d, exist_ok=True)

BASE_MODELS = [
    (
        os.path.join(DIFFUSION_DIR, "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"),
        "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors?download=true"
    ),
    (
        os.path.join(TEXT_ENC_DIR, "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
        "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors?download=true"
    ),
    (
        os.path.join(VAE_DIR, "minimax_h3_video_vae_fp16.safetensors"),
        "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors?download=true"
    ),
    (
        os.path.join(LORA_DIR, "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"),
        "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors?download=true"
    ),
]

CIVITAI_TOKEN = "c879d68b49e0b217aee0cf61001d03e0"
CIVITAI_LORAS = {
    "01_DR34ML4Y_All-In-One_NSFW_P1.safetensors": f"https://civitai.com/api/download/models/3405852?fileId=3297235&token={CIVITAI_TOKEN}",
    "02_MiniMax_H3_NSFW_Unlocked_V3.safetensors": f"https://civitai.com/api/download/models/3446226?fileId=3345243&token={CIVITAI_TOKEN}",
    "03_F4C3SPL4SH_Cumshot_v1.safetensors": f"https://civitai.com/api/download/models/3334780?fileId=3316861&token={CIVITAI_TOKEN}",
    "04_HMCumshot_V2.safetensors": f"https://civitai.com/api/download/models/3441237?fileId=3339252&token={CIVITAI_TOKEN}",
    "05_Epic_Cumshots_H3_ALPHA.safetensors": f"https://civitai.com/api/download/models/3202064?fileId=3083352&token={CIVITAI_TOKEN}",
    "06_Minimax_Cumshot_v1.safetensors": f"https://civitai.com/api/download/models/3290361?fileId=3174815&token={CIVITAI_TOKEN}",
    "07_Deepthroat_Face_Fuck_v01.safetensors": f"https://civitai.com/api/download/models/3374369?fileId=3262606&token={CIVITAI_TOKEN}",
    "08_Darings_Deepthroat_FL2VA_v02.safetensors": f"https://civitai.com/api/download/models/3226989?fileId=3109184&token={CIVITAI_TOKEN}",
    "09_H3_Throat_Time_v2.safetensors": f"https://civitai.com/api/download/models/3399886?fileId=3290337&token={CIVITAI_TOKEN}",
    "10_Messy_Blowjob_H3_v1.safetensors": f"https://civitai.com/api/download/models/3399472?fileId=3289886&token={CIVITAI_TOKEN}",
    "11_H3_VBVR_Pro.safetensors": f"https://civitai.com/api/download/models/3306139?fileId=3191174&token={CIVITAI_TOKEN}",
    "12_Better_Titfuck_v095.safetensors": f"https://civitai.com/api/download/models/3264280?fileId=3147835&token={CIVITAI_TOKEN}",
}

def download_file(dest, url):
    if os.path.exists(dest) and os.path.getsize(dest) > 1024 * 1024:
        return
    tmp_dest = dest + ".tmp"
    try:
        print(f"Downloading {os.path.basename(dest)}...", flush=True)
        subprocess.run(
            ["curl", "-fSL", "--retry", "3", "-o", tmp_dest, url],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE
        )
        os.replace(tmp_dest, dest)
        print(f"Completed: {os.path.basename(dest)}", flush=True)
    except Exception as e:
        if os.path.exists(tmp_dest):
            os.remove(tmp_dest)
        raise RuntimeError(f"Download failed ({os.path.basename(dest)}): {e}")

def ensure_base_models():
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda item: download_file(item[0], item[1]), BASE_MODELS))

def ensure_selected_loras(loras):
    needed = []
    for item in loras:
        name = item.get("name")
        strength = float(item.get("strength", 0))
        if name and strength != 0 and name in CIVITAI_LORAS:
            dest = os.path.join(LORA_DIR, name)
            if not (os.path.exists(dest) and os.path.getsize(dest) > 1024 * 1024):
                needed.append((dest, CIVITAI_LORAS[name]))
    if needed:
        with ThreadPoolExecutor(max_workers=3) as ex:
            list(ex.map(lambda item: download_file(item[0], item[1]), set(needed)))

base_executor = ThreadPoolExecutor(max_workers=1)
base_future = base_executor.submit(ensure_base_models)

log_file = open(COMFY_LOG, "w", encoding="utf-8")
comfy_proc = subprocess.Popen(
    ["python", "/comfyui/main.py", "--listen", "127.0.0.1", "--port", "8188"],
    stdout=log_file,
    stderr=subprocess.STDOUT
)

def wait_for_comfy():
    for i in range(180):
        if comfy_proc.poll() is not None:
            log_file.flush()
            with open(COMFY_LOG, "r", encoding="utf-8", errors="ignore") as f:
                boot_err = f.read()[-1500:]
            raise RuntimeError(f"ComfyUI exited early (code {comfy_proc.returncode}):\n{boot_err}")
        try:
            urllib.request.urlopen(f"http://{COMFY_HOST}/system_stats", timeout=2)
            print(f"ComfyUI started successfully in {i}s", flush=True)
            return True
        except Exception:
            time.sleep(1)
    raise RuntimeError("ComfyUI server failed to start within 180s")

wait_for_comfy()
base_future.result()

def snap_minimax_length(raw_len):
    """MiniMax H3 の有効フレームグリッド（17k + 5: 22, 39, 56, 73, 90...）に丸める"""
    val = max(5, int(raw_len))
    rem = (5 - (val % 17)) % 17
    return val + rem

def queue_prompt(prompt_workflow, client_id):
    p = {"prompt": prompt_workflow, "client_id": client_id}
    data = json.dumps(p).encode("utf-8")
    req = urllib.request.Request(
        f"http://{COMFY_HOST}/prompt",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as res:
            return json.loads(res.read())
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"ComfyUI HTTP {e.code}: {err_body}")

def get_history(prompt_id):
    with urllib.request.urlopen(f"http://{COMFY_HOST}/history/{prompt_id}") as res:
        return json.loads(res.read())

def handler(job):
    job_input = job.get("input", {})
    prompt_text = job_input.get("prompt", "")
    image_b64 = job_input.get("image_base64", "")
    width = int(job_input.get("width", 832))
    height = int(job_input.get("height", 480))
    length = snap_minimax_length(job_input.get("length", 73))
    steps = int(job_input.get("steps", 8))
    seed = int(job_input.get("seed", 42))
    use_turbo = bool(job_input.get("use_turbo", True))
    loras = job_input.get("loras", [])

    if not image_b64:
        return {"error": "image_base64 is required"}

    # 解像度を公式推奨の32の倍数に揃える
    width = max(256, (width // 32) * 32)
    height = max(256, (height // 32) * 32)

    ensure_selected_loras(loras)

    req_id = str(uuid.uuid4())
    input_filename = f"in_{req_id}.png"
    input_filepath = os.path.join(INPUT_DIR, input_filename)
    with open(input_filepath, "wb") as f:
        f.write(base64.b64decode(image_b64.split(",")[-1]))

    try:
        with open(WORKFLOW_PATH, "r", encoding="utf-8") as f:
            wf = json.load(f)

        wf["10"]["inputs"]["image"] = input_filename
        wf["11"]["inputs"]["width"] = width
        wf["11"]["inputs"]["height"] = height

        wf["30"]["inputs"]["first_frame"] = ["11", 0]
        wf["30"]["inputs"]["prompt"] = prompt_text
        wf["30"]["inputs"]["width"] = width
        wf["30"]["inputs"]["height"] = height
        wf["30"]["inputs"]["length"] = length

        wf["41"]["inputs"]["noise_seed"] = seed
        wf["44"]["inputs"]["steps"] = steps
        wf["50"]["inputs"]["filename_prefix"] = f"out_{req_id}"

        # Turbo LoRA とカスタム LoRA（最大3スロット）のモデルチェーン接続
        current_model_ref = ["1", 0]
        if use_turbo:
            wf["4"]["inputs"]["model"] = current_model_ref
            wf["4"]["inputs"]["strength_model"] = 1.0
            current_model_ref = ["4", 0]
        else:
            del wf["4"]

        lora_node_ids = ["5", "6", "7"]
        for idx, node_id in enumerate(lora_node_ids):
            if idx < len(loras) and loras[idx].get("name") and float(loras[idx].get("strength", 0)) != 0:
                wf[node_id]["inputs"]["lora_name"] = loras[idx]["name"]
                wf[node_id]["inputs"]["strength_model"] = float(loras[idx]["strength"])
                wf[node_id]["inputs"]["model"] = current_model_ref
                current_model_ref = [node_id, 0]
            else:
                del wf[node_id]

        # BasicGuider と BasicScheduler に最終モデルを接続
        wf["42"]["inputs"]["model"] = current_model_ref
        wf["44"]["inputs"]["model"] = current_model_ref

        client_id = str(uuid.uuid4())
        queued = queue_prompt(wf, client_id)
        prompt_id = queued["prompt_id"]

        while True:
            history = get_history(prompt_id)
            if prompt_id in history:
                outputs = history[prompt_id].get("outputs", {})
                for node_id, node_out in outputs.items():
                    videos = node_out.get("gifs") or node_out.get("videos") or []
                    if videos:
                        vid_info = videos[0]
                        vid_path = os.path.join(
                            OUTPUT_DIR,
                            vid_info.get("subfolder", ""),
                            vid_info["filename"]
                        )
                        with open(vid_path, "rb") as vf:
                            vid_b64 = base64.b64encode(vf.read()).decode("utf-8")
                        os.remove(vid_path)
                        return {"video": vid_b64}
                return {"error": "Video output not found in ComfyUI history"}
            time.sleep(1)
    except Exception as e:
        return {"error": str(e)}
    finally:
        if os.path.exists(input_filepath):
            os.remove(input_filepath)

runpod.serverless.start({"handler": handler})
