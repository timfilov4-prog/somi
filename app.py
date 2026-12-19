import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

from model import Cfg, GPT, generate

REPO_ID = "Aman8668643/Somi"
TEMP, TOP_K, MAX_NEW, REP = 0.7, 40, 120, 1.15
SYSTEM_PROMPT = "Ты дружелюбный и полезный ИИ-помощник."

app = FastAPI()

# --- скачиваем веса с Hugging Face при старте контейнера ---
model_path = hf_hub_download(repo_id=REPO_ID, filename="model.pt")
tok_path = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")

tok = Tokenizer.from_file(tok_path)
USER_ID, ASSIST_ID, END_ID = [tok.token_to_id(t) for t in ("<|user|>", "<|assistant|>", "<|end|>")]

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(model_path, map_location=dev)
chat_model = GPT(Cfg(**ck["cfg"])).to(dev)
chat_model.load_state_dict(ck["model"])
chat_model.eval()
ctx = chat_model.c.ctx

sys_ids = (
    tok.encode(
        f"<|user|> [Система: {SYSTEM_PROMPT}] <|assistant|> "
        f"Хорошо, я буду следовать этой роли. <|end|>"
    ).ids
    if SYSTEM_PROMPT
    else []
)

# история чата в памяти процесса, по session_id. Сбрасывается при рестарте/сне Render.
sessions: dict[str, list] = {}


class ChatIn(BaseModel):
    message: str
    session_id: str = "default"
    reset: bool = False


class ChatOut(BaseModel):
    reply: str


@app.get("/")
def health():
    return {"status": "ok", "device": dev}


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn):
    if body.reset or body.session_id not in sessions:
        sessions[body.session_id] = []
    turns = sessions[body.session_id]

    user_ids = tok.encode(f"<|user|> {body.message} <|assistant|>").ids

    while turns and len(sys_ids) + sum(len(u) + len(a) for u, a in turns) + len(user_ids) > ctx - MAX_NEW:
        turns.pop(0)

    prompt = sys_ids + [i for u, a in turns for i in u + a] + user_ids[-(ctx - len(sys_ids) - MAX_NEW):]

    with torch.inference_mode():
        out = generate(
            chat_model, prompt, {END_ID, USER_ID},
            max_new=MAX_NEW, temp=TEMP, top_k=TOP_K, rep=REP,
        )

    reply = tok.decode(out).strip()
    turns.append((user_ids, out + [END_ID]))
    sessions[body.session_id] = turns

    return ChatOut(reply=reply)
