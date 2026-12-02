import os
import json
import time
import uuid
import base64
import urllib.request
import urllib.parse
import subprocess
import runpod

COMFY_HOST = "127.0.0.1:8188"
INPUT_DIR = "/comfyui/input"
OUTPUT_DIR = "/comfyui/output"
WORKFLOW_PATH = "/workflow_minimax_h3.json"

# コンテナ起動時にComfyUIサーバーをバックグラウンドで立ち上げる
subprocess.Popen(
    ["python", "/comfyui/main.py", "--listen", "127.0.0.1", "--port", "8188", "--fp8_e4m3fn-unet"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL
)

def wait_for_comfy():
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://{COMFY_HOST}/system_stats", timeout=2)
            return True
        except Exception:
            time.sleep(1)
    raise RuntimeError("ComfyUI server failed to start")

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
    
    # app22.py から送信されるパラメータを取得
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

    # 1. Base64画像を一時ファイルとして /comfyui/input に保存
    req_id = str(uuid.uuid4())
    input_filename = f"in_{req_id}.png"
    input_filepath = os.path.join(INPUT_DIR, input_filename)
    with open(input_filepath, "wb") as f:
        f.write(base64.b64decode(image_b64.split(",")[-1]))

    try:
        # 2. ワークフローJSONを読み込み、パラメータを書き換え
        with open(WORKFLOW_PATH, "r", encoding="utf-8") as f:
            wf = json.load(f)

        # ※ノードIDは書き出した workflow_minimax_h3.json のIDに合わせて調整します
        wf["10"]["inputs"]["image"] = input_filename          # LoadImageノード
        wf["20"]["inputs"]["text"] = prompt_text              # Positive Promptノード
        wf["21"]["inputs"]["text"] = neg_prompt               # Negative Promptノード
        wf["30"]["inputs"]["width"] = width                   # EmptyLatentVideoノード
        wf["30"]["inputs"]["height"] = height
        wf["30"]["inputs"]["length"] = length
        wf["40"]["inputs"]["seed"] = seed                     # KSamplerノード
        wf["40"]["inputs"]["steps"] = steps
        wf["40"]["inputs"]["cfg"] = cfg
        wf["50"]["inputs"]["filename_prefix"] = f"out_{req_id}" # VideoCombineノード

        # 3. ComfyUIへ実行キューを送信し完了待機
        client_id = str(uuid.uuid4())
        queued = queue_prompt(wf, client_id)
        prompt_id = queued["prompt_id"]

        while True:
            history = get_history(prompt_id)
            if prompt_id in history:
                outputs = history[prompt_id].get("outputs", {})
                # SaveVideo / VHS_VideoCombine の出力MP4を探索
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
