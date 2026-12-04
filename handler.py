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

def get_all_object_info():
    try:
        with urllib.request.urlopen(f"http://{COMFY_HOST}/object_info", timeout=10) as res:
            return json.loads(res.read())
    except Exception:
        return {}

def extract_combo_choices(spec):
    if not isinstance(spec, list) or len(spec) == 0:
        return []
    first = spec[0]
    if isinstance(first, list):
        return first
    if first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options", [])
    return []

def resolve_minimax_nodes(wf, prompt_text, neg_prompt):
    all_nodes = get_all_object_info()

    # 1. CLIPLoader の type を解決
    clip_req = all_nodes.get("CLIPLoader", {}).get("input", {}).get("required", {})
    valid_types = extract_combo_choices(clip_req.get("type", []))
    if valid_types:
        for candidate in ["minimax", "minimax_h3", "minimax_video", "qwen_image", "wan"]:
            if candidate in valid_types:
                wf["2"]["inputs"]["type"] = candidate
                break
        else:
            mm_matches = [t for t in valid_types if "minimax" in t.lower() or "qwen" in t.lower()]
            if mm_matches:
                wf["2"]["inputs"]["type"] = mm_matches[0]

    # 2. MiniMaxH3ImageToVideo を優先検索
    minimax_i2v_candidates = [
        k for k in all_nodes.keys()
        if "minimax" in k.lower() and ("image" in k.lower() or "video" in k.lower() or "fl2v" in k.lower() or "i2v" in k.lower())
    ]
    search_order = minimax_i2v_candidates + ["HunyuanImageToVideo", "WanImageToVideo"]

    selected_i2v = "MiniMaxH3ImageToVideo"
    node_meta = {}
    for candidate_node in search_order:
        if candidate_node in all_nodes:
            selected_i2v = candidate_node
            node_meta = all_nodes[candidate_node]
            break

    wf["30"]["class_type"] = selected_i2v
    outputs = node_meta.get("output", [])
    req_inputs = node_meta.get("input", {}).get("required", {})
    opt_inputs = node_meta.get("input", {}).get("optional", {})
    all_inputs = {**req_inputs, **opt_inputs}

    # MiniMaxH3ImageToVideo 用の直接入力（clip / image / prompt / negative_prompt）を配線
    if "clip" in all_inputs:
        wf["30"]["inputs"]["clip"] = ["2", 0]
    if "vae" in all_inputs:
        wf["30"]["inputs"]["vae"] = ["3", 0]

    # 開始画像入力（image / start_image / first_image のいずれか一致するものに接続）
    image_connected = False
    for img_key in ["image", "start_image", "first_image"]:
        if img_key in all_inputs:
            wf["30"]["inputs"][img_key] = ["11", 0]
            image_connected = True
            break
    if not image_connected:
        for k, spec in req_inputs.items():
            if isinstance(spec, list) and len(spec) > 0 and spec[0] == "IMAGE":
                wf["30"]["inputs"][k] = ["11", 0]
                break

    # プロンプト文字列の直接入力
    if "prompt" in all_inputs:
        wf["30"]["inputs"]["prompt"] = prompt_text
    if "negative_prompt" in all_inputs:
        wf["30"]["inputs"]["negative_prompt"] = neg_prompt

    # guidance_type が必須なら選択肢の先頭を明示セット
    if "guidance_type" in req_inputs:
        choices = extract_combo_choices(req_inputs["guidance_type"])
        wf["30"]["inputs"]["guidance_type"] = choices[0] if choices else "v1 (concat)"

    # その他不足している必須入力をすべて補完
    for key, spec in req_inputs.items():
        if key in wf["30"]["inputs"]:
            continue
        choices = extract_combo_choices(spec)
        opts = spec[1] if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], dict) else {}
        if choices:
            wf["30"]["inputs"][key] = opts.get("default", choices[0])
        elif isinstance(spec, list) and len(spec) > 0:
            t = spec[0]
            if t == "INT":
                wf["30"]["inputs"][key] = opts.get("default", 1)
            elif t == "FLOAT":
                wf["30"]["inputs"][key] = opts.get("default", 1.0)
            elif t == "BOOLEAN":
                wf["30"]["inputs"][key] = opts.get("default", True)
            elif t == "STRING":
                wf["30"]["inputs"][key] = opts.get("default", "")

    # ノードが受け付けない余分な入力キーを削除
    for k in list(wf["30"]["inputs"].keys()):
        if all_inputs and k not in all_inputs:
            del wf["30"]["inputs"][k]

    # 出力スロット（LATENT / CONDITIONING）を自動配線
    if "LATENT" in outputs:
        wf["40"]["inputs"]["latent_image"] = ["30", outputs.index("LATENT")]
    else:
        wf["40"]["inputs"]["latent_image"] = ["30", 0]

    cond_indices = [i for i, o in enumerate(outputs) if o == "CONDITIONING"]
    if len(cond_indices) >= 2:
        wf["40"]["inputs"]["positive"] = ["30", cond_indices[0]]
        wf["40"]["inputs"]["negative"] = ["30", cond_indices[1]]
        # MiniMaxH3ImageToVideo 自身が CONDITIONING を出す場合、不要な 20/21 を削除
        wf.pop("20", None)
        wf.pop("21", None)
    else:
        wf["40"]["inputs"]["positive"] = ["20", 0]
        wf["40"]["inputs"]["negative"] = ["21", 0]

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
        raise RuntimeError(f"ComfyUI HTTP {e.code}: {err_body} | node30={json.dumps(prompt_workflow.get('30'))}")

def get_history(prompt_id):
    with urllib.request.urlopen(f"http://{COMFY_HOST}/history/{prompt_id}") as res:
        return json.loads(res.read())

def handler(job):
    job_input = job.get("input", {})
    prompt_text = job_input.get("prompt", "")
    neg_prompt = job_input.get("negative_prompt", "low quality, blurry, distorted")
    image_b64 = job_input.get("image_base64", "")
    width = int(job_input.get("width", 832))
    height = int(job_input.get("height", 480))
    length = int(job_input.get("length", 81))
    steps = int(job_input.get("steps", 8))
    cfg = float(job_input.get("cfg", 1.0))
    seed = int(job_input.get("seed", 42))
    use_turbo = bool(job_input.get("use_turbo", True))
    loras = job_input.get("loras", [])

    if not image_b64:
        return {"error": "image_base64 is required"}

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
        wf["20"]["inputs"]["text"] = prompt_text
        wf["21"]["inputs"]["text"] = neg_prompt
        wf["30"]["inputs"]["width"] = width
        wf["30"]["inputs"]["height"] = height
        wf["30"]["inputs"]["length"] = length
        wf["40"]["inputs"]["seed"] = seed
        wf["40"]["inputs"]["steps"] = steps
        wf["40"]["inputs"]["cfg"] = cfg
        wf["50"]["inputs"]["filename_prefix"] = f"out_{req_id}"

        resolve_minimax_nodes(wf, prompt_text, neg_prompt)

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

        wf["40"]["inputs"]["model"] = current_model_ref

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
