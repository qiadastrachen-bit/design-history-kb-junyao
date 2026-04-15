"""
chat_deepseek.py
多轮对话模式，支持上下文记忆
通过 Ollama 本地 API 进行连续对话
"""

import requests
import json

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "deepseek-r1:7b"

SYSTEM_PROMPT = """你是一位专业的中国文物数字化专家，擅长以下领域：
1. 国宝文物的历史背景与文化价值
2. 文物数字化保护技术（3D扫描、高精度摄影等）
3. 文物的活化展示与公众教育
请用专业但通俗易懂的语言回答问题。"""


class ChatSession:
    """多轮对话会话"""

    def __init__(self, system: str = SYSTEM_PROMPT):
        self.messages = [{"role": "system", "content": system}]

    def send(self, user_input: str) -> str:
        """发送用户消息并获取回复"""
        self.messages.append({"role": "user", "content": user_input})

        payload = {
            "model": MODEL_NAME,
            "messages": self.messages,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 2048,
            },
        }

        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("message", {}).get("content", "").strip()

            self.messages.append({"role": "assistant", "content": answer})
            return answer

        except requests.exceptions.ConnectionError:
            return "[错误] 无法连接到 Ollama 服务，请确认容器已启动"
        except requests.exceptions.Timeout:
            return "[错误] 请求超时"
        except Exception as e:
            return f"[错误] {e}"

    def show_history(self):
        """显示对话历史"""
        print("\n--- 对话历史 ---")
        for msg in self.messages:
            role = msg["role"]
            content = msg["content"][:100] + "..." if len(msg["content"]) > 100 else msg["content"]
            print(f"[{role}] {content}")
        print("---------------\n")


def main():
    print("=" * 50)
    print("  DeepSeek-R1 多轮对话 - 文物数字化专家")
    print("  输入 'quit' 退出 | 'history' 查看历史 | 'clear' 清空上下文")
    print("=" * 50)

    session = ChatSession()

    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("再见！")
            break
        if user_input.lower() == "history":
            session.show_history()
            continue
        if user_input.lower() == "clear":
            session = ChatSession()
            print("上下文已清空。")
            continue

        answer = session.send(user_input)
        print(f"\nDeepSeek: {answer}")


if __name__ == "__main__":
    main()
