import os
import json
import time
import uuid
import base64
import urllib.request
import urllib.error
import subprocess
import runpod

COMFY_HOST = "127.0.0.1:8188"
INPUT_DIR = "/comfyui/input"
OUTPUT_DIR = "/comfyui/output"
WORKFLOW_PATH = "/workflow_minimax_h3.json"
COMFY_LOG = "/tmp/comfyui_boot.log"

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

def resolve_minimax_nodes(wf):
    """ComfyUIの実環境から有効なCLIPLoaderのtypeとI2Vノード名を自動判定して反映"""
    clip_info = get_object_info("CLIPLoader")
    valid_types = (
        clip_info.get("CLIPLoader", {})
        .get("input", {})
        .get("required", {})
        .get("type", [[]])[0]
    )
    if valid_types:
        # minimax / minimax_h3 / qwen の優先順で一致するものを選択
        for candidate in ["minimax", "minimax_h3", "minimax_video", "qwen_image", "wan"]:
            if candidate in valid_types:
                wf["2"]["inputs"]["type"] = candidate
                break
        else:
            mm_matches = [t for t in valid_types if "minimax" in t.lower() or "qwen" in t.lower()]
            if mm_matches:
                wf["2"]["inputs"]["type"] = mm_matches[0]

    # MiniMax H3 専用の I2V ノードが存在すれば優先使用（なければ WanImageToVideo を維持）
    for i2v_node in ["MiniMaxImageToVideo", "MinimaxImageToVideo", "HunyuanImageToVideo", "WanImageToVideo"]:
        info = get_object_info(i2v_node)
        if i2v_node in info:
            wf["30"]["class_type"] = i2v_node
            break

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

    req_id = str(uuid.uuid4())
    input_filename = f"in_{req_id}.png"
    input_filepath = os.path.join(INPUT_DIR, input_filename)
    with open(input_filepath, "wb") as f:
        f.write(base64.b64decode(image_b64.split(",")[-1]))

    try:
        with open(WORKFLOW_PATH, "r", encoding="utf-8") as f:
            wf = json.load(f)

        resolve_minimax_nodes(wf)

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

        # Turbo ノードの接続制御
        current_model_ref = ["1", 0]
        if use_turbo:
            wf["4"]["inputs"]["model"] = current_model_ref
            wf["4"]["inputs"]["strength_model"] = 1.0
            current_model_ref = ["4", 0]
        else:
            del wf["4"]

        # カスタム LoRA（最大3スロット）の動的接続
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
