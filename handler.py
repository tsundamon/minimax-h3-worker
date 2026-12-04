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
LORA_DIR = "/comfyui/models/loras"
WORKFLOW_PATH = "/workflow_minimax_h3.json"
COMFY_LOG = "/tmp/comfyui_boot.log"

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LORA_DIR, exist_ok=True)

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

def download_one_lora(filename):
    url = CIVITAI_LORAS.get(filename)
    if not url:
        return
    dest = os.path.join(LORA_DIR, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 1024 * 1024:
        return
    tmp_dest = dest + ".tmp"
    try:
        subprocess.run(
            ["curl", "-fSL", "--retry", "3", "-o", tmp_dest, url],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE
        )
        os.replace(tmp_dest, dest)
        print(f"Downloaded LoRA: {filename}", flush=True)
    except Exception as e:
        print(f"Failed to download {filename}: {e}", flush=True)
        if os.path.exists(tmp_dest):
            os.remove(tmp_dest)
        raise RuntimeError(f"LoRA download failed ({filename}): {e}")

def ensure_selected_loras(loras):
    """リクエストで実際に選択されたLoRAのみ並列ダウンロード（未選択時は0秒）"""
    needed = []
    for item in loras:
        name = item.get("name")
        strength = float(item.get("strength", 0))
        if name and strength != 0 and name in CIVITAI_LORAS:
            dest = os.path.join(LORA_DIR, name)
            if not (os.path.exists(dest) and os.path.getsize(dest) > 1024 * 1024):
                needed.append(name)
    if needed:
        with ThreadPoolExecutor(max_workers=3) as ex:
            list(ex.map(download_one_lora, set(needed)))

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

def get_object_info(node_name):
    try:
        with urllib.request.urlopen(f"http://{COMFY_HOST}/object_info/{node_name}", timeout=5) as res:
            return json.loads(res.read())
    except Exception:
        return {}

def fill_missing_required_inputs(node_inputs, req_spec):
    """ComfyUIノードの必須入力定義を参照し、未設定の項目に有効なデフォルト値を自動補完する"""
    for key, spec in req_spec.items():
        if key in node_inputs:
            continue
        if not isinstance(spec, list) or len(spec) == 0:
            continue
        type_or_choices = spec[0]
        opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}

        if isinstance(type_or_choices, list) and len(type_or_choices) > 0:
            node_inputs[key] = opts.get("default", type_or_choices[0])
        elif type_or_choices == "INT":
            node_inputs[key] = opts.get("default", 1)
        elif type_or_choices == "FLOAT":
            node_inputs[key] = opts.get("default", 1.0)
        elif type_or_choices == "BOOLEAN":
            node_inputs[key] = opts.get("default", True)
        elif type_or_choices == "STRING":
            node_inputs[key] = opts.get("default", "")

def resolve_minimax_nodes(wf):
    """ComfyUIの実環境からCLIPLoaderのtypeとI2Vノード名・必須入力・出力スロットを自動配線"""
    clip_info = get_object_info("CLIPLoader")
    valid_types = (
        clip_info.get("CLIPLoader", {})
        .get("input", {})
        .get("required", {})
        .get("type", [[]])[0]
    )
    if valid_types:
        for candidate in ["minimax", "minimax_h3", "minimax_video", "qwen_image", "wan"]:
            if candidate in valid_types:
                wf["2"]["inputs"]["type"] = candidate
                break
        else:
            mm_matches = [t for t in valid_types if "minimax" in t.lower() or "qwen" in t.lower()]
            if mm_matches:
                wf["2"]["inputs"]["type"] = mm_matches[0]

    selected_i2v = "WanImageToVideo"
    node_meta = {}
    for i2v_node in ["MiniMaxImageToVideo", "MinimaxImageToVideo", "HunyuanImageToVideo", "WanImageToVideo"]:
        info = get_object_info(i2v_node)
        if i2v_node in info:
            selected_i2v = i2v_node
            node_meta = info[i2v_node]
            break

    wf["30"]["class_type"] = selected_i2v
    outputs = node_meta.get("output", [])
    req_inputs = node_meta.get("input", {}).get("required", {})
    opt_inputs = node_meta.get("input", {}).get("optional", {})
    all_inputs = {**req_inputs, **opt_inputs}

    # 不要な入力キーを削除
    for k in list(wf["30"]["inputs"].keys()):
        if all_inputs and k not in all_inputs:
            del wf["30"]["inputs"][k]

    # 不足している必須入力（guidance_type 等）を自動補完
    fill_missing_required_inputs(wf["30"]["inputs"], req_inputs)

    # KSampler(ノード40)への出力インデックスを自動判定
    if "LATENT" in outputs:
        latent_idx = outputs.index("LATENT")
        wf["40"]["inputs"]["latent_image"] = ["30", latent_idx]
    else:
        wf["40"]["inputs"]["latent_image"] = ["30", 0]

    cond_indices = [i for i, o in enumerate(outputs) if o == "CONDITIONING"]
    if len(cond_indices) >= 2:
        wf["40"]["inputs"]["positive"] = ["30", cond_indices[0]]
        wf["40"]["inputs"]["negative"] = ["30", cond_indices[1]]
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
        raise RuntimeError(f"ComfyUI HTTP {e.code}: {err_body}")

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

        resolve_minimax_nodes(wf)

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
