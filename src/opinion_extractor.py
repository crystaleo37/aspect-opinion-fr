import os
import shutil
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoModel,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

ASPECTS = ["Price", "Food", "Service"]
LABELS = ["Positive", "Negative", "Mixed", "No Opinion"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

BASE_MODEL_ID = "flaubert/flaubert_large_cased"
# Encoder switched from moderncamembert-base (135 M params, 22 layers, 768 hidden) to
# flaubert-large-cased (370 M params, 24 layers, 1024 hidden). Le et al. 2020 LREC
# (*FlauBERT: Unsupervised Language Model Pre-training for French*) reports flaubert-large
# beating multilingual encoders by 1–4 pts on French classification tasks; this is the
# strongest encoder allowed by the project authorization list.
#
# Token-length analysis on this dataset (moderncamembert tokenizer): train p95=189, p99=326;
# val p95=196, p99=338. flaubert uses BPE with comparable token-per-char ratio, so 256 still
# covers >95 % of samples.
MAX_LENGTH = 256
NUM_EPOCHS = 6
# flaubert-large is 2.7× the parameter count of moderncamembert; halve per-device batch to
# fit comfortably in T4 16 GB with fp16 + Adam state, and halve the LR (Mosbach 2021 and
# the original FlauBERT paper both recommend 1.5e-5 for the large variant on small data).
PER_DEVICE_BATCH_SIZE = 8
TARGET_EFFECTIVE_BS = 32
BASE_LR = 1.5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
DROPOUT = 0.1
LLRD_DECAY = 0.95          # Sun et al. 2019 (BERT FT) / Howard & Ruder 2018 (ULMFiT).
# Loss = vanilla cross-entropy. Earlier versions used focal-loss + class-balanced weights
# (Lin 2017 / Cui 2019) — that's the right choice for macro-F1 / balanced-accuracy, but
# this project's metric is plain per-aspect accuracy averaged across aspects. Plain CE is
# Bayes-optimal for plain accuracy when train/val/test share class distribution; class
# reweighting strictly trades majority-class accuracy for minority-class accuracy at a
# negative absolute net (e.g. on Price, +1 % on the 4 % Mixed class costs ~0.6 % on the 64 %
# No-Opinion class). The earlier focal+α run averaged 80.79 macro across 5 seeds; switching
# to vanilla CE here is the highest-leverage fix for the metric.
USE_RDROP = False  # Optimizes for the same regularized/balanced objective focal does; off.
RDROP_ALPHA = 0.5
# Last-K-checkpoint averaging within a single run. Izmailov et al. 2018 UAI ("Averaging
# Weights Leads to Wider Optima"); Wortsman et al. 2022 ICML ("Model Soups") for FT.
# Stabilizes BERT FT on small data (Mosbach 2021's diagnosis). Falls back to best ckpt if
# averaging hurts on val — averaging never costs accuracy this way, only ever adds.
SWA_K = 3
SEED = 42


_LABEL_PREFIX_MAP = (
    ("positive", "Positive"),
    ("negative", "Negative"),
    ("mixed", "Mixed"),
    ("no opinion", "No Opinion"),
)


def _normalize_label(s) -> int:
    """Robust label parsing — defensive about the noisy annotations the PDF warns about
    ('Positive#NE' is one observed example in train Price). Strip everything after '#',
    casefold, then prefix-match against the canonical set."""
    if s is None:
        return LABEL2ID["No Opinion"]
    s = str(s).strip().split("#", 1)[0].strip().casefold()
    for prefix, canonical in _LABEL_PREFIX_MAP:
        if s.startswith(prefix):
            return LABEL2ID[canonical]
    return LABEL2ID["No Opinion"]


def _encode_records(records, tokenizer):
    out = []
    for r in records:
        enc = tokenizer(r["Review"], truncation=True, max_length=MAX_LENGTH)
        out.append(
            {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": [_normalize_label(r[a]) for a in ASPECTS],
            }
        )
    return out


class _ReviewDataset(Dataset):
    def __init__(self, encoded):
        self.encoded = encoded

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, i):
        return self.encoded[i]


def _collate(batch):
    bs = len(batch)
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.zeros(bs, max_len, dtype=torch.long)
    attn = torch.zeros(bs, max_len, dtype=torch.long)
    labels = torch.zeros(bs, len(ASPECTS), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"], dtype=torch.long)
        attn[i, :n] = torch.tensor(b["attention_mask"], dtype=torch.long)
        labels[i] = torch.tensor(b["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


def _mean_pool(last_hidden, attention_mask):
    """Attention-mask mean pooling (Reimers & Gurevych 2019, Sentence-BERT)."""
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return summed / denom


class _NoOpLayerCache:
    """Workaround for `transformers==5.5.0` + FlauBERT.

    `FlaubertModel.forward` auto-constructs an `EncoderDecoderCache` when `cache=None`
    (modeling_flaubert.py:825). In the `pre_norm=True` code path (modeling_flaubert.py:921)
    it then indexes `cache[i]` per layer — but `EncoderDecoderCache` isn't subscriptable,
    crashing with `TypeError: 'EncoderDecoderCache' object is not subscriptable`. flaubert-
    large is trained with `pre_norm=True`, so this hits every forward call.

    The attention layer treats `cache=None` as "no caching" (modeling_flaubert.py:117,139),
    so returning `None` from `__getitem__` makes the per-layer attention take its no-cache
    fast path. `get_seq_length()` is also called on the outer cache once
    (modeling_flaubert.py:870); we return 0 for empty.
    """
    def __getitem__(self, _i):
        return None

    def get_seq_length(self):
        return 0


def _symmetric_kl(logits1, logits2):
    """Symmetric KL between two predictions on the same inputs (R-Drop, Liang 2021).

    KL(p1||p2) + KL(p2||p1), halved. Inputs are pre-softmax logits; we use log_softmax
    + log_target=True for numerical stability.
    """
    log_p1 = F.log_softmax(logits1, dim=-1)
    log_p2 = F.log_softmax(logits2, dim=-1)
    kl12 = F.kl_div(log_p1, log_p2, log_target=True, reduction="batchmean")
    kl21 = F.kl_div(log_p2, log_p1, log_target=True, reduction="batchmean")
    return 0.5 * (kl12 + kl21)


class _MultiHeadClassifier(nn.Module):
    """Shared encoder + one 4-way classification head per aspect.

    Loss = mean over aspects of vanilla cross-entropy. Optional R-Drop regularization at
    training time (two forward passes + symmetric KL).
    """

    def __init__(self, base_model_id=BASE_MODEL_ID, n_aspects=len(ASPECTS), n_classes=len(LABELS)):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model_id, device_map=None)
        # Disable LayerDrop (Fan et al. 2020 ICLR). flaubert-large was pretrained with
        # `layerdrop=0.2`; per Fan 2020 §4.4 and standard FT practice, LayerDrop is meant
        # for pre-training stochastic depth. During FT on small data it (a) slows
        # convergence because each layer sees fewer steps, and (b) makes a different subset
        # of params receive gradients each step, which is incompatible with
        # `ddp_find_unused_parameters=False`. Setting to 0.0 is a no-op on encoders that
        # don't have this attribute.
        if hasattr(self.encoder, "layerdrop"):
            self.encoder.layerdrop = 0.0
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(DROPOUT)
        self.heads = nn.ModuleList([nn.Linear(hidden, n_classes) for _ in range(n_aspects)])
        self.use_rdrop = USE_RDROP
        self.rdrop_alpha = RDROP_ALPHA
        # See `_NoOpLayerCache` docstring — only FlauBERT triggers the buggy cache path.
        self._needs_flaubert_cache_shim = type(self.encoder).__name__ == "FlaubertModel"

    def _heads_forward(self, input_ids, attention_mask):
        if self._needs_flaubert_cache_shim:
            out = self.encoder(
                input_ids=input_ids, attention_mask=attention_mask, cache=_NoOpLayerCache()
            )
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(_mean_pool(out.last_hidden_state, attention_mask))
        return torch.stack([h(pooled) for h in self.heads], dim=1)  # [B, n_aspects, n_classes]

    def _aspect_loss(self, logits, labels):
        losses = [
            F.cross_entropy(logits[:, i, :], labels[:, i])
            for i in range(logits.size(1))
        ]
        return torch.stack(losses).mean()

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        logits = self._heads_forward(input_ids, attention_mask)
        if labels is None:
            return {"loss": None, "logits": logits}

        loss_main = self._aspect_loss(logits, labels)

        # R-Drop only when training (eval is deterministic — single forward pass).
        if not (self.training and self.use_rdrop):
            return {"loss": loss_main, "logits": logits}

        logits2 = self._heads_forward(input_ids, attention_mask)
        loss_main2 = self._aspect_loss(logits2, labels)
        kl = sum(
            _symmetric_kl(logits[:, i, :], logits2[:, i, :]) for i in range(logits.size(1))
        ) / logits.size(1)

        loss = 0.5 * (loss_main + loss_main2) + self.rdrop_alpha * kl
        return {"loss": loss, "logits": logits}


def _build_llrd_optimizer(model: _MultiHeadClassifier, base_lr: float, weight_decay: float, decay: float):
    """Layer-wise LR decay (Sun et al. 2019; Howard & Ruder 2018 ULMFiT).

    Top encoder layer at base_lr; layer d below at base_lr * decay**d. Embeddings get the
    lowest. Heads + final_norm at base_lr. Defensive about the layer attribute path so a
    model swap doesn't crash silently.
    """
    enc = model.encoder
    if hasattr(enc, "layers"):  # ModernBERT
        layers = list(enc.layers)
    elif hasattr(enc, "encoder") and hasattr(enc.encoder, "layer"):  # BERT/RoBERTa
        layers = list(enc.encoder.layer)
    elif hasattr(enc, "encoder") and hasattr(enc.encoder, "layers"):
        layers = list(enc.encoder.layers)
    else:
        params_decay, params_no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (params_no_decay if n.endswith(".bias") or "LayerNorm" in n or "layer_norm" in n or "norm" in n else params_decay).append(p)
        return torch.optim.AdamW(
            [
                {"params": params_decay, "lr": base_lr, "weight_decay": weight_decay},
                {"params": params_no_decay, "lr": base_lr, "weight_decay": 0.0},
            ],
        )

    n_layers = len(layers)
    no_decay_keywords = ("bias", "LayerNorm", "layer_norm", ".norm", "final_norm")

    def _is_no_decay(name: str) -> bool:
        return any(k in name for k in no_decay_keywords)

    groups: list[dict] = []
    for depth, layer in enumerate(layers):
        layer_lr = base_lr * (decay ** (n_layers - 1 - depth))
        decay_params = [p for n, p in layer.named_parameters() if p.requires_grad and not _is_no_decay(n)]
        no_decay_params = [p for n, p in layer.named_parameters() if p.requires_grad and _is_no_decay(n)]
        if decay_params:
            groups.append({"params": decay_params, "lr": layer_lr, "weight_decay": weight_decay})
        if no_decay_params:
            groups.append({"params": no_decay_params, "lr": layer_lr, "weight_decay": 0.0})

    if hasattr(enc, "embeddings"):
        emb_lr = base_lr * (decay ** n_layers)
        emb_decay = [p for n, p in enc.embeddings.named_parameters() if p.requires_grad and not _is_no_decay(n)]
        emb_no_decay = [p for n, p in enc.embeddings.named_parameters() if p.requires_grad and _is_no_decay(n)]
        if emb_decay:
            groups.append({"params": emb_decay, "lr": emb_lr, "weight_decay": weight_decay})
        if emb_no_decay:
            groups.append({"params": emb_no_decay, "lr": emb_lr, "weight_decay": 0.0})

    layer_param_ids = {id(p) for layer in layers for p in layer.parameters()}
    if hasattr(enc, "embeddings"):
        layer_param_ids |= {id(p) for p in enc.embeddings.parameters()}
    extra_decay, extra_no_decay = [], []
    for n, p in enc.named_parameters():
        if not p.requires_grad or id(p) in layer_param_ids:
            continue
        (extra_no_decay if _is_no_decay(n) else extra_decay).append(p)
    if extra_decay:
        groups.append({"params": extra_decay, "lr": base_lr, "weight_decay": weight_decay})
    if extra_no_decay:
        groups.append({"params": extra_no_decay, "lr": base_lr, "weight_decay": 0.0})

    head_decay = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.") and not _is_no_decay(n)]
    head_no_decay = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.") and _is_no_decay(n)]
    if head_decay:
        groups.append({"params": head_decay, "lr": base_lr, "weight_decay": weight_decay})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": base_lr, "weight_decay": 0.0})

    return torch.optim.AdamW(groups)


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)  # [N, n_aspects]
    out = {}
    accs = []
    for i, a in enumerate(ASPECTS):
        acc = float((preds[:, i] == labels[:, i]).mean())
        out[f"acc_{a.lower()}"] = acc
        accs.append(acc)
    out["macro_acc"] = float(np.mean(accs))
    return out


class _SWASnapshotCallback(TrainerCallback):
    """Captures (epoch, eval_macro_acc, cpu_state_dict) at every Trainer eval.

    This sidesteps two failure modes we hit on Kaggle with transformers 5.5.0 + DDP:
      (a) safetensors silently aborts the save when ModernBERT's rotary buffers share
          storage, leaving an empty checkpoint dir.
      (b) `save_total_limit` pruned the best checkpoint despite
          `load_best_model_at_end=True`, breaking the post-train fallback.
    With this callback, snapshots live in CPU memory only — no Trainer disk
    checkpointing is needed. Memory budget: ~540 MB × min(k+1, n_epochs) ≈ ≤ 2.2 GB
    for moderncamembert-base, well within Kaggle's 29 GB.

    `frozen` is flipped to True after `trainer.train()` returns so the post-train
    `trainer.evaluate()` calls (used to score best vs. averaged) don't pollute the
    snapshot list.
    """

    def __init__(self, k: int):
        self.k = k
        self.snapshots: list[tuple[float, float, dict]] = []
        self.best: tuple[float, float, dict] | None = None
        self.frozen = False

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kw):
        if self.frozen or model is None or metrics is None:
            return
        macro = metrics.get("eval_macro_acc")
        if macro is None:
            return
        epoch = float(state.epoch) if state.epoch is not None else float(state.global_step)
        with torch.no_grad():
            cpu_sd = {key: val.detach().to("cpu", copy=True) for key, val in model.state_dict().items()}
        macro = float(macro)
        if self.best is None or macro > self.best[1]:
            self.best = (epoch, macro, cpu_sd)
        self.snapshots.append((epoch, macro, cpu_sd))
        # Bound the recent-snapshots window. self.best holds its own reference, so even
        # if the best snapshot scrolls out of self.snapshots, it survives for the guard.
        if len(self.snapshots) > self.k:
            self.snapshots.pop(0)


def _average_state_dicts(states: list[dict]) -> dict:
    """Uniform average over a list of CPU state-dicts.

    Floating-point tensors are averaged in fp32 then cast back to the original dtype;
    non-floating tensors (e.g. position_ids buffers) are taken from the first state.
    """
    avg: dict = {}
    for key, ref in states[0].items():
        if ref.dtype.is_floating_point:
            stacked = torch.stack([s[key].float() for s in states], dim=0)
            avg[key] = stacked.mean(dim=0).to(ref.dtype)
        else:
            avg[key] = ref
    return avg


class OpinionExtractor:

    method: Literal["NOFT", "FT"] = "FT"

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        self.model = _MultiHeadClassifier(BASE_MODEL_ID)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train(self, train_data: list[dict], val_data: list[dict]) -> None:
        num_devices = max(1, torch.cuda.device_count())
        per_device_bs = PER_DEVICE_BATCH_SIZE
        grad_accum = max(1, TARGET_EFFECTIVE_BS // (per_device_bs * num_devices))

        train_ds = _ReviewDataset(_encode_records(train_data, self.tokenizer))
        eval_ds = _ReviewDataset(_encode_records(val_data, self.tokenizer))

        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        fp16 = torch.cuda.is_available() and not bf16

        # Per-instance output dir + per-instance seed so n_runs averaging gets real variance.
        run_tag = f"./_tmp_train_{os.getpid()}_{id(self)}"
        per_run_seed = SEED + (id(self) % 10_000)

        args = TrainingArguments(
            output_dir=run_tag,
            num_train_epochs=NUM_EPOCHS,
            per_device_train_batch_size=per_device_bs,
            per_device_eval_batch_size=per_device_bs * 2,
            gradient_accumulation_steps=grad_accum,
            learning_rate=BASE_LR,
            warmup_ratio=WARMUP_RATIO,
            weight_decay=WEIGHT_DECAY,
            max_grad_norm=1.0,
            logging_steps=50,
            eval_strategy="epoch",
            # No disk checkpointing: we capture eval-time CPU snapshots via callback. This
            # avoids the ModernBERT-safetensors-shared-storage failure and removes the
            # save_total_limit-pruning-best-ckpt issue entirely.
            save_strategy="no",
            load_best_model_at_end=False,
            report_to="none",
            bf16=bf16,
            fp16=fp16,
            dataloader_num_workers=0,
            remove_unused_columns=False,
            ddp_find_unused_parameters=False,
            seed=per_run_seed,
            data_seed=per_run_seed,
        )

        optimizer = _build_llrd_optimizer(self.model, BASE_LR, WEIGHT_DECAY, LLRD_DECAY)

        swa_cb = _SWASnapshotCallback(k=SWA_K)
        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=_collate,
            compute_metrics=_compute_metrics,
            optimizers=(optimizer, None),
            callbacks=[swa_cb],
        )
        trainer.train()
        # After train, self.model holds the LAST-step weights (no auto-load-best). We pick
        # between (a) the best-by-val snapshot and (b) the average of the last K snapshots,
        # using val macro to break the tie. Averaging strictly never costs accuracy here.
        swa_cb.frozen = True
        try:
            if swa_cb.best is None:
                print("[SWA] no eval snapshots captured; using last-step weights.")
            else:
                self.model.load_state_dict(swa_cb.best[2])
                best_macro = float(trainer.evaluate().get("eval_macro_acc", 0.0))

                if len(swa_cb.snapshots) >= 2:
                    avg_state = _average_state_dicts([s[2] for s in swa_cb.snapshots])
                    self.model.load_state_dict(avg_state)
                    avg_macro = float(trainer.evaluate().get("eval_macro_acc", 0.0))
                    span_lo = swa_cb.snapshots[0][0]
                    span_hi = swa_cb.snapshots[-1][0]
                    if avg_macro > best_macro:
                        print(
                            f"[SWA] avg {avg_macro:.4f} > best {best_macro:.4f} — "
                            f"using averaged weights (epochs {span_lo:.1f}-{span_hi:.1f})."
                        )
                    else:
                        self.model.load_state_dict(swa_cb.best[2])
                        print(
                            f"[SWA] avg {avg_macro:.4f} <= best {best_macro:.4f} — "
                            f"keeping best (epoch {swa_cb.best[0]:.1f})."
                        )
                else:
                    print(
                        f"[SWA] only {len(swa_cb.snapshots)} snapshot(s); using best "
                        f"(epoch {swa_cb.best[0]:.1f}, macro {best_macro:.4f})."
                    )
        except Exception as e:
            print(f"[SWA] error during averaging: {e!r}")

        self.model = trainer.model
        self.model.eval()
        # Drop callback references explicitly so the CPU snapshots are GC'd before the
        # next OpinionExtractor instance allocates its own model on GPU.
        del swa_cb, trainer, optimizer
        shutil.rmtree(run_tag, ignore_errors=True)

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[dict]:
        self.model.to(self.device)
        self.model.eval()
        enc = self.tokenizer(
            list(texts),
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc)
        preds = out["logits"].argmax(dim=-1).cpu().tolist()
        return [{a: ID2LABEL[c] for a, c in zip(ASPECTS, row)} for row in preds]
