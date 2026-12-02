import os
import json
import time
import uuid
import base64
import urllib.request
import subprocess
import runpod

COMFY_HOST = "127.0.0.1:8188"
INPUT_DIR = "/comfyui/input"
OUTPUT_DIR = "/comfyui/output"
WORKFLOW_PATH = "/workflow_minimax_h3.json"

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ComfyUIのエラー内容がRunPodのLogsに表示されるよう、標準出力・エラー出力をそのまま出す
comfy_proc = subprocess.Popen(
    ["python", "/comfyui/main.py", "--listen", "127.0.0.1", "--port", "8188"]
)

def wait_for_comfy():
    for i in range(180):
        # 途中でComfyUIがクラッシュしていたら即座に知らせる
        if comfy_proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited early with code {comfy_proc.returncode}")
        try:
            urllib.request.urlopen(f"http://{COMFY_HOST}/system_stats", timeout=2)
            print(f"ComfyUI started successfully in {i}s")
            return True
        except Exception:
            time.sleep(1)
    raise RuntimeError("ComfyUI server failed to start within 180s")

wait_for_comfy()

def queue_prompt(prompt_workflow, client_id):
    p = {"prompt": prompt_workflow, "client_id": client_id}
    data = json.dumps(p).encode("utf-8")
    req = urllib.request.Request(
        f"http://{COMFY_HOST}/prompt",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as res:
        return json.loads(res.read())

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
    steps = int(job_input.get("steps", 6))
    cfg = float(job_input.get("cfg", 1.0))
    seed = int(job_input.get("seed", 42))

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

        wf["10"]["inputs"]["image"] = input_filename
        wf["20"]["inputs"]["text"] = prompt_text
        wf["21"]["inputs"]["text"] = neg_prompt
        wf["30"]["inputs"]["width"] = width
        wf["30"]["inputs"]["height"] = height
        wf["30"]["inputs"]["length"] = length
        wf["40"]["inputs"]["seed"] = seed
        wf["40"]["inputs"]["steps"] = steps
        wf["40"]["inputs"]["cfg"] = cfg
        wf["50"]["inputs"]["filename_prefix"] = f"out_{req_id}"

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
