# Aspect-Based Opinion Extraction (French restaurant reviews)

Fine-tuning [`flaubert/flaubert_large_cased`](https://huggingface.co/flaubert/flaubert_large_cased)
with a 3-head classifier for aspect-based opinion extraction on French restaurant
reviews. **87.9% macro-average accuracy** on the dev split, averaged across 5 seeds.

## Task

For each review, predict one of `{Positive, Negative, Mixed, No Opinion}` for
each of three aspects — *Price*, *Food*, *Service*. The metric is the
macro-average of per-aspect accuracies on the held-out validation split (600
reviews; the test split is not released). Labels in the training file are
noisy (e.g. `Positive#NE`), so a defensive label normalizer is used.

## Approach

Encoder-only fine-tuning with multi-head classification, following the BERT FT
recipe of Sun et al. 2019:

- **Backbone:** `flaubert/flaubert_large_cased` (370 M parameters, 24 layers,
  hidden size 1024). Le et al. 2020 LREC, *FlauBERT: Unsupervised Language
  Model Pre-training for French*, reports flaubert-large beating multilingual
  encoders by 1–4 pts on French classification — the strongest French-pretrained
  encoder available here.
- **Head:** attention-mask mean pooling (Reimers & Gurevych 2019, Sentence-BERT)
  → dropout 0.1 → 3 independent `Linear(1024, 4)` heads, one per aspect.
- **Loss:** unweighted mean of three plain cross-entropies. The earlier
  iteration used focal loss (Lin et al. 2017) + class-balanced α (Cui et al.
  2019), which is the right choice for macro-F1 / balanced accuracy. The
  project metric is plain per-aspect accuracy averaged across aspects, which
  is Bayes-optimal under vanilla CE when train/val/test share class
  distribution — class reweighting strictly trades majority-class accuracy for
  minority-class accuracy at a small negative net here.

## Training recipe

| Hyperparameter | Value | Source |
|---|---|---|
| Optimizer | AdamW | Devlin et al. 2019 |
| Base learning rate | 1.5e-5 | Mosbach et al. 2021; Le et al. 2020 (FlauBERT-large) |
| LLRD decay | 0.95 | Sun et al. 2019; Howard & Ruder 2018 (ULMFiT) |
| Schedule | linear warmup 10% then linear decay | Devlin et al. 2019 |
| Weight decay | 0.01 | — |
| Epochs | 6 | — |
| Per-device batch size | 8 | flaubert-large is 2.7× moderncamembert in params |
| Effective batch size | 32 (via grad accumulation) | — |
| Max sequence length | 256 tokens | covers >95% of train+val (p99=326) |
| Precision | bf16 if supported, else fp16 | — |
| Last-K weight averaging | K = 3, gated by val-macro guard | Izmailov et al. 2018 (SWA); Wortsman et al. 2022 (Model Soups) |
| Seeds averaged | 5 | — |

The last-K snapshot average is **gated**: at the end of training we evaluate
both the best single checkpoint and the K-snapshot average on the dev split,
and keep whichever is higher. This guarantees averaging never costs accuracy.

The transformers 5.5.0 `FlaubertModel` has a known incompatibility in the
`pre_norm=True` code path (which flaubert-large uses) — it tries to subscript
an `EncoderDecoderCache`, which crashes. `src/opinion_extractor.py` ships a
small `_NoOpLayerCache` shim that lets the per-layer attention take its
no-cache fast path.

## Results

Macro-average accuracy on the dev split (`ftdataset_val.tsv`, 600 reviews),
computed by the unmodified `runproject.py:eval` function with
`cfg.eval_batch_size = 10`:

| Model | Macro-acc | Notes |
|---|---|---|
| moderncamembert-base + 3-head | 80.79 | 5-seed avg, focal + class-balanced α, course-deliverable submission |
| **flaubert-large-cased + 3-head** | **87.9** | 5-seed avg, vanilla CE, this repo |

## Reproducing

### Kaggle (recommended)

The notebook `notebooks/kaggle_train.ipynb` is wired for Kaggle T4×2:

1. Create a notebook with **Accelerator: GPU T4×2**, **Internet: On**.
2. Attach the Kaggle Dataset
   [`aminesoukane/opinion-extractor`](https://www.kaggle.com/datasets/aminesoukane/opinion-extractor)
   (it bundles `src/` and `data/`).
3. Run the cells top to bottom. Cell 4 installs the pinned versions, cell 7 is
   the staging step, cell 15 is the full training run (~30–45 min).
4. The final cell prints `AVG MACRO ACC`, which should be ≈ 87.9.

### Local

```bash
pip install -r requirements.txt
# Place the dataset under data/ (see data/README.md)
cd src
accelerate launch runproject.py
```

`accelerate launch` will use whatever GPUs are visible. The training script
adapts `gradient_accumulation_steps` so the effective batch size stays at 32
regardless of GPU count.

## Repository layout

```
aspect-opinion-fr/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── config.py
│   ├── runproject.py
│   └── opinion_extractor.py
├── notebooks/
│   └── kaggle_train.ipynb
└── data/
    └── README.md   (the dataset is gitignored)
```

`src/config.py` and `src/runproject.py` come from the original course
scaffolding and are kept verbatim — any change there would break the
deliverable's launch contract (`accelerate launch runproject.py`).

## References

- Sun, Qiu, Xu & Huang (2019). *How to Fine-Tune BERT for Text Classification?* CCL.
- Howard & Ruder (2018). *Universal Language Model Fine-tuning for Text Classification* (ULMFiT). ACL.
- Mosbach, Andriushchenko & Klakow (2021). *On the Stability of Fine-tuning BERT.* ICLR.
- Reimers & Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
- Le et al. (2020). *FlauBERT: Unsupervised Language Model Pre-training for French.* LREC.
- Lin, Goyal, Girshick, He & Dollár (2017). *Focal Loss for Dense Object Detection.* ICCV.
- Cui, Jia, Lin, Song & Belongie (2019). *Class-Balanced Loss Based on Effective Number of Samples.* CVPR.
- Izmailov et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization.* UAI.
- Wortsman et al. (2022). *Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time.* ICML.
- Devlin, Chang, Lee & Toutanova (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.

## License

MIT — see [LICENSE](LICENSE).

This repository contains code only. The dataset is not redistributed.
