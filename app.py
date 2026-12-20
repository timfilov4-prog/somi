import os
import gc
import json
import datetime
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

from model import Cfg, GPT, generate, rope_cache

REPO_ID = "Aman8668643/Somi"
TEMP, TOP_K, MAX_NEW, REP = 0.7, 40, 80, 1.15
SYSTEM_PROMPT = "Ты дружелюбный и полезный ИИ-помощник."

# 2 потока вместо 1: немного памяти на thread-pool отдаём ради заметно
# более быстрой генерации (один поток был слишком медленным и упирался
# в таймауты клиентов на длинных ответах)
torch.set_num_threads(2)

app = FastAPI()

# --- CORS: разрешаем сайту стучаться с браузера ---
# "*" — разрешить с любого домена. Если знаешь конкретный домен сайта,
# замени на список вида ["https://твой-сайт.com"] — так безопаснее.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- скачиваем веса с Hugging Face при старте контейнера ---
model_path = hf_hub_download(repo_id=REPO_ID, filename="model.pt")
tok_path = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")

tok = Tokenizer.from_file(tok_path)
USER_ID, ASSIST_ID, END_ID = [tok.token_to_id(t) for t in ("<|user|>", "<|assistant|>", "<|end|>")]

dev = "cuda" if torch.cuda.is_available() else "cpu"

# --- экономная загрузка: без двойного выделения памяти ---
# mmap=True не грузит файл в RAM целиком, а модель создаётся на "meta"
# устройстве (без реального выделения под случайные веса), и state_dict
# подставляется напрямую (assign=True), а не копируется поверх.
ck = torch.load(model_path, map_location="cpu", mmap=True, weights_only=False)
cfg = Cfg(**ck["cfg"])

with torch.device("meta"):
    chat_model = GPT(cfg)

chat_model.load_state_dict(ck["model"], assign=True, strict=False)

# rope-буферы (persistent=False) не входят в state_dict и остались "meta" —
# пересчитываем их заново на реальном устройстве
cos, sin = rope_cache(cfg.ctx, cfg.d // cfg.heads)
chat_model.cos = cos.to(dev)
chat_model.sin = sin.to(dev)

chat_model = chat_model.to(dev).to(torch.bfloat16)
chat_model.eval()

del ck
gc.collect()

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

# --- логирование диалогов ---
# ВАЖНО: это файл на диске контейнера. Он переживёт сон free-тира,
# но стирается при каждом новом деплое (git push -> редеплой стартует
# контейнер с чистого листа). Для долгосрочного хранения логи надо
# периодически куда-то выгружать (например, в приватный датасет на HF) —
# спроси, если понадобится, добавлю.
LOG_PATH = "dialogs.jsonl"


def log_turn(session_id: str, message: str, reply: str):
    entry = {
        "ts": datetime.datetime.utcnow().isoformat() + "Z",
        "session_id": session_id,
        "message": message,
        "reply": reply,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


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

    log_turn(body.session_id, body.message, reply)

    return ChatOut(reply=reply)


@app.get("/logs")
def get_logs(limit: int = 200):
    if not os.path.exists(LOG_PATH):
        return {"entries": []}

    with open(LOG_PATH, encoding="utf-8") as f:
        lines = f.readlines()[-limit:]

    return {"entries": [json.loads(line) for line in lines]}
