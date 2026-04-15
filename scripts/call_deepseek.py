"""
call_deepseek.py
单次调用 DeepSeek-R1:7b 模型进行对话
通过 Ollama 本地 API 发送请求
"""

import requests
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "deepseek-r1:7b"


def call_deepseek(prompt: str, system: str = "你是一位专业的中国文物数字化专家。") -> str:
    """调用 DeepSeek 模型，返回生成的回复文本"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "num_predict": 1024,
        },
    }

    print(f"正在调用 {MODEL_NAME} ...")
    print(f"问题: {prompt}\n")

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        answer = data.get("response", "").strip()
        print(f"回答:\n{answer}")
        return answer

    except requests.exceptions.ConnectionError:
        print("[错误] 无法连接到 Ollama 服务，请确认容器已启动：docker ps")
        return ""
    except requests.exceptions.Timeout:
        print("[错误] 请求超时，模型推理时间过长")
        return ""
    except Exception as e:
        print(f"[错误] {e}")
        return ""


if __name__ == "__main__":
    test_prompt = "请用200字介绍秘色瓷莲花碗的历史价值。"
    call_deepseek(test_prompt)
