# non fouling as example
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import os
import pandas as pd
from lightning.pytorch import seed_everything

seed_everything(1986)
# -------------------------
# Process from source
# -------------------------
m1 = [
    '[PAD]','A','R','N','D','C','Q','E','G','H',
    'I','L','K','M','F','P','S','T','W','Y','V'
]
m2 = dict(zip(
    ['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','L',
    'A','G','V','E','S','I','K','R','D','T','P','N',
    'Q','F','Y','M','H','C','W','X','U','B','Z','O'],
    range(30)
))
# Create reverse mapping
reverse_m2 = {v: k for k, v in m2.items()}
sequences = []
labels = []

# Load and process positive sequences
print("Processing positive sequences...")
with np.load('nf-positive.npz') as pos:
    pos_data = pos['arr_0']
for seq in pos_data:
    sequence = ''.join(reverse_m2[token] for token in seq if token != 0)
    sequences.append(sequence)
    labels.append(1)

# Load and process negative sequences
print("Processing negative sequences...")
with np.load('nf-negative.npz') as neg:
    neg_data = neg['arr_0']
for seq in neg_data:
    sequence = ''.join(reverse_m2[token] for token in seq if token != 0)
    sequences.append(sequence)
    labels.append(0)
    
# Build a DataFrame and add stable IDs
ids = [f"seq_{i:06d}" for i in range(len(sequences))]
df = pd.DataFrame({
    "id": ids,
    "sequence": sequences,
    "label": labels,
})
print("Before dedup:", len(df))

df = (
    df
    .drop_duplicates(subset=["sequence"])   # keep first occurrence
    .reset_index(drop=True)
)

print("After dedup:", len(df))
# Save to CSV
df.to_csv("nf_all.csv", index=False)
print("Saved nf_all.csv")

# Save as FASTA for MMseqs
with open("nf_all.fasta", "w") as f:
    for seq_id, seq in zip(df["id"], df["sequence"]):
        f.write(f">{seq_id}\n{seq}\n")

print("Saved nf_all.fasta")

# -------------------------
# RUN MMSEQS IN TERMINAL
# -------------------------

# -------------------------
"""
mkdir -p mmseqs_tmp

mmseqs createdb nf_all.fasta nfDB

mmseqs cluster nfDB nfDB_clu mmseqs_tmp \
  --min-seq-id 0.3 -c 0.8 --cov-mode 0

mmseqs createtsv nfDB nfDB nfDB_clu clusters-nf.tsv
"""
# -------------------------


# -------------------------
# Split based on clusters
# -------------------------

train_fraction = 0.8
csv_path = "nf_all.csv"
clusters_tsv = "clusters-nf.tsv"
rng = np.random.default_rng()

df = pd.read_csv(csv_path)   # must contain: id, sequence, label

# Map id -> index
id_to_index = {sid: i for i, sid in enumerate(df["id"])}

# Read MMseqs clusters
cluster_map = {}  # member_id -> cluster_id (rep_id)
with open(clusters_tsv) as f:
    for line in f:
        if not line.strip():
            continue
        rep_id, member_id = line.strip().split('\t')
        cluster_map[member_id] = rep_id

# Handle singleton sequences (not clustered)
for sid in df["id"]:
    if sid not in cluster_map:
        cluster_map[sid] = sid

# Invert to cluster_id -> dataset indices
cluster_to_indices = {}
for sid, cid in cluster_map.items():
    idx = id_to_index[sid]
    cluster_to_indices.setdefault(cid, []).append(idx)

# Shuffle clusters
cluster_ids = list(cluster_to_indices.keys())
rng.shuffle(cluster_ids)

# Assign clusters to splits
total_n = len(df)
train_target = int(train_fraction * total_n)

train_indices = []
val_indices = []
current_train = 0

for cid in cluster_ids:
    indices = cluster_to_indices[cid]
    if current_train + len(indices) <= train_target:
        train_indices.extend(indices)
        current_train += len(indices)
    else:
        val_indices.extend(indices)

# Create split column
split = np.full(total_n, "val", dtype=object)
split[train_indices] = "train"

# ===== Master CSV with split =====
df_with_split = df.copy()
df_with_split["split"] = split
df_with_split.to_csv("nf_meta_with_split.csv", index=False)

# ===== Other CSVs =====
df_train = df_with_split[df_with_split["split"] == "train"].reset_index(drop=True)
df_val   = df_with_split[df_with_split["split"] == "val"].reset_index(drop=True)

df_train.to_csv("nf_train.csv", index=False)
df_val.to_csv("nf_val.csv", index=False)

# ===== Quick sanity output =====
print("Split counts:")
print(df_with_split["split"].value_counts())
print()
print(f"Train size: {len(df_train)}")
print(f"Val size:   {len(df_val)}")
print("Wrote:")
print("  - sol_meta_with_split.csv")
print("  - sol_train.csv")
print("  - sol_val.csv")

import os
import numpy as np
import torch
import pandas as pd
from tqdm import tqdm
from datasets import Dataset, DatasetDict, Features, Value, Sequence
from transformers import AutoModelForMaskedLM

import sys
from tokenizer.my_tokenizers import SMILES_SPE_Tokenizer

MAX_LENGTH = 768
BATCH_SIZE = 128

TRAIN_CSV = "./Classifier_Weight/training_data_cleaned/nf_smiles_train.csv"
VAL_CSV   = "./Classifier_Weight/training_data_cleaned/nf_smiles_val.csv"

SMILES_COL = "SMILES"
LABEL_COL  = "label"

OUT_POOLED = "./Classifier_Weight/training_data_cleaned/nf/nf_smiles_with_embeddings"
OUT_FULL   = OUT_POOLED + "_unpooled"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

tokenizer = SMILES_SPE_Tokenizer(
    "./Classifier_Weight/tokenizer/new_vocab.txt",
    "./Classifier_Weight/tokenizer/new_splits.txt",
)

embedding_model = AutoModelForMaskedLM.from_pretrained("aaronfeller/PeptideCLM-23M-all").roformer
embedding_model.to(device).eval()

H = int(embedding_model.config.hidden_size)

def get_special_ids(tokenizer):
    cand = [
        getattr(tokenizer, "pad_token_id", None),
        getattr(tokenizer, "cls_token_id", None),
        getattr(tokenizer, "sep_token_id", None),
        getattr(tokenizer, "bos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(tokenizer, "mask_token_id", None),
    ]
    return sorted({x for x in cand if x is not None})

SPECIAL_IDS = get_special_ids(tokenizer)
SPECIAL_IDS_T = torch.tensor(SPECIAL_IDS, device=device, dtype=torch.long) if len(SPECIAL_IDS) else None

@torch.no_grad()
def embed_batch_return_both(batch_sequences):
    tok = tokenizer(
        batch_sequences,
        return_tensors="pt",
        padding=True,
        max_length=MAX_LENGTH,
        truncation=True,
    )
    input_ids = tok["input_ids"].to(device)
    attention_mask = tok["attention_mask"].to(device)

    out = embedding_model(input_ids=input_ids, attention_mask=attention_mask)
    last_hidden = out.last_hidden_state  # (B,L,H)

    valid = attention_mask.bool()
    if SPECIAL_IDS_T is not None and SPECIAL_IDS_T.numel() > 0:
        valid = valid & (~torch.isin(input_ids, SPECIAL_IDS_T))

    # pooled
    valid_f = valid.unsqueeze(-1).float()
    summed = torch.sum(last_hidden * valid_f, dim=1)
    denom = torch.clamp(valid_f.sum(dim=1), min=1e-9)
    pooled = (summed / denom).detach().cpu().numpy().astype(np.float32)  # (B,H)

    # unpooled lists
    token_emb_list, mask_list, lengths = [], [], []
    for b in range(last_hidden.size(0)):
        hb = last_hidden[b, valid[b]]  # (Li,H)
        hb = hb.detach().cpu().to(torch.float16).numpy()
        Li = int(hb.shape[0])
        token_emb_list.append(hb.tolist())          # list[list[float]]
        mask_list.append([1] * Li)                  # list[int]
        lengths.append(Li)

    return pooled, token_emb_list, mask_list, lengths

# Features for the unpooled dataset (nested lists)
full_features = Features({
    "sequence": Value("string"),
    "label": Value("int64"),
    "embedding": Sequence(Sequence(Value("float16"), length=H)),  # (Li,H)
    "attention_mask": Sequence(Value("int8")),                    # (Li,)
    "length": Value("int64"),
})

# Features for pooled dataset (fixed H)
pooled_features = Features({
    "sequence": Value("string"),
    "label": Value("int64"),
    "embedding": Sequence(Value("float32"), length=H),            # (H,)
})

def load_df(csv_path):
    df = pd.read_csv(csv_path).dropna(subset=[SMILES_COL, LABEL_COL]).reset_index(drop=True)
    df["sequence"] = df[SMILES_COL].astype(str)
    labels = pd.to_numeric(df[LABEL_COL], errors="coerce")
    df = df.loc[~labels.isna()].reset_index(drop=True)
    df["label"] = labels.loc[~labels.isna()].astype(int).values
    return df[["sequence", "label"]]

def make_full_generator(df):
    seqs = df["sequence"].tolist()
    labs = df["label"].tolist()

    for i in tqdm(range(0, len(seqs), BATCH_SIZE), desc="Embedding batches"):
        batch_seqs = seqs[i:i+BATCH_SIZE]
        batch_labs = labs[i:i+BATCH_SIZE]

        _, token_emb_list, mask_list, lengths = embed_batch_return_both(batch_seqs)

        for s, y, emb, m, L in zip(batch_seqs, batch_labs, token_emb_list, mask_list, lengths):
            yield {
                "sequence": s,
                "label": int(y),
                "embedding": emb,
                "attention_mask": m,
                "length": int(L),
            }

def make_pooled_generator(df):
    seqs = df["sequence"].tolist()
    labs = df["label"].tolist()

    for i in tqdm(range(0, len(seqs), BATCH_SIZE), desc="Embedding batches (pooled)"):
        batch_seqs = seqs[i:i+BATCH_SIZE]
        batch_labs = labs[i:i+BATCH_SIZE]

        pooled, _, _, _ = embed_batch_return_both(batch_seqs)

        for j, (s, y) in enumerate(zip(batch_seqs, batch_labs)):
            yield {
                "sequence": s,
                "label": int(y),
                "embedding": pooled[j].tolist(),  # (H,)
            }

def build_split(df, out_dir, which="full"):
    os.makedirs(out_dir, exist_ok=True)
    if which == "full":
        ds = Dataset.from_generator(
            make_full_generator,
            gen_kwargs={"df": df},
            features=full_features
        )
    else:
        ds = Dataset.from_generator(
            make_pooled_generator,
            gen_kwargs={"df": df},
            features=pooled_features
        )
    ds.save_to_disk(out_dir)
    return ds

train_df = load_df(TRAIN_CSV)
val_df   = load_df(VAL_CSV)

# pooled
train_pooled = build_split(train_df, os.path.join(OUT_POOLED, "train"), which="pooled")
val_pooled   = build_split(val_df,   os.path.join(OUT_POOLED, "val"),   which="pooled")
ds_pooled = DatasetDict({"train": train_pooled, "val": val_pooled})
ds_pooled.save_to_disk(OUT_POOLED)

print(ds_pooled)


# unpooled
train_full = build_split(train_df, os.path.join(OUT_FULL, "train"), which="full")
val_full   = build_split(val_df,   os.path.join(OUT_FULL, "val"),   which="full")
ds_full = DatasetDict({"train": train_full, "val": val_full})
ds_full.save_to_disk(OUT_FULL)

print(ds_full)