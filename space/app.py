import os, re, json, time
ZERO = os.getenv("SPACES_ZERO_GPU") is not None
if ZERO:
    import spaces                      # must be imported before torch
import torch, torch.nn as nn, gradio as gr
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModel, AutoConfig

REPO = "Hassanali-codes/fake-news-3models"
DEVICE = "cpu"
path = snapshot_download(REPO)
vocab = json.load(open(f"{path}/vocab.json"))
MAX_LEN = json.load(open(f"{path}/config.json"))["max_len"]
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
bert_cfg = AutoConfig.from_pretrained("bert-base-uncased")

class BertBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_config(bert_cfg)
        self.lstm = nn.LSTM(768, 128, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3); self.out = nn.Linear(256, 2)
    def forward(self, ids, mask):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        packed = nn.utils.rnn.pack_padded_sequence(h, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        _, (hn, _) = self.lstm(packed)
        return self.out(self.drop(torch.cat([hn[0], hn[1]], 1)))

class EnhancedBert(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_config(bert_cfg)
        self.head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2))
    def forward(self, ids, mask):
        return self.head(self.bert(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])

class CnnLstm(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab) + 2, 100, padding_idx=0)
        self.conv = nn.Conv1d(100, 128, 5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(128, 64, batch_first=True)
        self.drop = nn.Dropout(0.3); self.out = nn.Linear(64, 2)
    def forward(self, ids, mask=None):
        x = self.emb(ids).transpose(1, 2)
        x = self.pool(torch.relu(self.conv(x))).transpose(1, 2)
        _, (hn, _) = self.lstm(x)
        return self.out(self.drop(hn[-1]))

def load(model, name):
    model.load_state_dict(torch.load(f"{path}/{name}.pt", map_location="cpu", weights_only=True))
    return model.to(DEVICE).eval()

MODELS = {"a": load(BertBiLSTM(), "model_a"), "b": load(CnnLstm(), "model_b"), "c": load(EnhancedBert(), "model_c")}

def clean(t):   # same cleaning as training
    t = re.sub(r"<[^>]+>|http\S+", " ", str(t))
    t = re.sub(r"^.{0,60}\(Reuters\)\s*-?", " ", t)
    t = re.sub(r"reuters", " ", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()

def encode(key, text):
    if key == "b":
        ids = torch.zeros(1, MAX_LEN, dtype=torch.long)
        seq = [vocab.get(w, 1) for w in re.findall(r"[a-z']+", text.lower())[:MAX_LEN]]
        ids[0, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return ids, torch.ones_like(ids)
    e = tok([text], truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return e["input_ids"], e["attention_mask"]

def predict(text):
    text = clean(text)
    if len(text) < 30:
        raise gr.Error("Please enter at least 30 characters of news text.")
    results = {}
    with torch.no_grad():
        for key, model in MODELS.items():
            start = time.time()
            ids, mask = encode(key, text)
            p = torch.softmax(model(ids.to(DEVICE), mask.to(DEVICE)), 1)[0, 1].item()
            results[key] = {"fake_probability": p, "ms": (time.time() - start) * 1000}
    return {"models": results, "words": len(text.split()), "device": DEVICE}

if ZERO:
    @spaces.GPU
    def unused_gpu_function():   # ZeroGPU Space needs at least one
        pass

demo = gr.Interface(predict, gr.Textbox(lines=10, label="News article"), gr.JSON(label="Result"),
                    title="Fake news detection: 3 models", api_name="predict", flagging_mode="never")
demo.launch(share=os.getenv("SHARE") == "1", show_error=True)
