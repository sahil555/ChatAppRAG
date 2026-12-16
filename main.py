import requests
import numpy as np
import pandas as pd
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBEDDINGS_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:7b"

def embed(text: str):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBEDDINGS_MODEL, "text": text})
    return np.array(r.json()["embeddings"], dtype=np.float32)

def ask_llm(prompt: str) -> str:
    r = requests.post(f"{OLLAMA}/api/chat", 
        json={"model": CHAT_MODEL, "stream": False, 
        "messages": [{"role": "user", "content": prompt}]
    })
    return r.json()["message"]["content"]


if __name__ == "__main__":
    print(embed("Where is my girl?"))
