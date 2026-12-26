"""Только локальный OpenAI-совместимый сервер. Прокси окружения не используются."""
import json
import http.client
import os
from time import perf_counter

MODEL = "qwen2.5-14b-instruct"


def chat(messages, tools=None, limit=135):
    api = http.client.HTTPConnection("127.0.0.1", int(os.getenv("LLM_PORT","18467")),timeout=100)
    request = dict(model=MODEL, messages=messages, temperature=0, seed=42, max_tokens=limit)
    if tools:
        request.update(tools=tools, tool_choice="auto")
    started = perf_counter()
    try:
        api.request("POST","/v1/chat/completions",json.dumps(request, ensure_ascii=False).encode(),{"Content-Type":"application/json"})
        response = api.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"Local API HTTP {response.status}")
        choice = data["choices"][0]
        return dict(message=choice["message"], usage=data.get("usage",{}),
                    finish=choice["finish_reason"], seconds=round(perf_counter()-started,4))
    finally:
        api.close()
