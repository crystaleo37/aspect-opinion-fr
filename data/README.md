# Data

The dataset (`ftdataset_train.tsv`, 4,009 rows; `ftdataset_val.tsv`, 600 rows;
held-out test split is not released) is the course-provided corpus of French
restaurant reviews annotated for the three aspects *Price*, *Food*, *Service* —
each labelled with one of {Positive, Negative, Mixed, No Opinion}.

It is **not redistributed in this repository**. To run training locally, drop
the two TSVs into this folder so the layout matches what `src/runproject.py`
expects:

```
data/
├── ftdataset_train.tsv
└── ftdataset_val.tsv
```

The Kaggle workflow (`notebooks/kaggle_train.ipynb`) attaches the dataset at
runtime from the Kaggle Dataset `aminesoukane/opinion-extractor` and stages it
into `/kaggle/working/nlpproject/`, so no local copy is needed when training
on Kaggle.
