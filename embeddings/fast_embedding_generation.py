import pandas as pd
import numpy as np
import torch
from transformers import AutoModelForMaskedLM
from datasets import Dataset
import sys
from tqdm import tqdm
from tokenizer.my_tokenizers import SMILES_SPE_Tokenizer

# Configuration
MAX_LENGTH = 768
BATCH_SIZE = 128  # Adjust based on your GPU memory

# Setup device
if torch.cuda.is_available():
    device = torch.device('cuda:6')
    print(f"Using device: {device}")
else:
    device = torch.device('cpu')
    print(f"CUDA not available. Using device: {device}")
    print("To use GPU, reinstall PyTorch with CUDA support:")

# Load tokenizer and model
print("Loading tokenizer and model...")
tokenizer = SMILES_SPE_Tokenizer(
    '/scratch/pranamlab/sophtang/home/scoring/PeptideCLM/tokenizer/new_vocab.txt', 
    '/scratch/pranamlab/sophtang/home/scoring/PeptideCLM/tokenizer/new_splits.txt'
)

embedding_model = AutoModelForMaskedLM.from_pretrained('aaronfeller/PeptideCLM-23M-all').roformer
embedding_model.to(device)
embedding_model.eval()

# Load CSV file
print("Loading CSV file...")
csv_path = "/scratch/pranamlab/sophtang/home/scoring/functions/nonfouling/combined_nonfouling.csv"
df = pd.read_csv(csv_path)

sequences = df['SMILES'].tolist()
labels = df['LABEL'].tolist()
print(f"Total sequences: {len(sequences)}")
print(f"First sequence: {sequences[0]}")

# Filter sequences by length (faster - no tokenization)
print("Filtering sequences by length...")
valid_data = []
for seq, label in zip(sequences, labels):
    if not isinstance(seq, str):
        continue
    # Quick pre-filter: tokenize once to check length
    tokenized = tokenizer(seq, return_tensors='pt', max_length=MAX_LENGTH, truncation=True)
    if tokenized['input_ids'].shape[1] <= MAX_LENGTH:
        valid_data.append((seq, label))

filtered_sequences = [item[0] for item in valid_data]
filtered_labels = [item[1] for item in valid_data]
print(f"Filtered sequences: {len(filtered_sequences)}")

# Generate embeddings in batches
print("Generating embeddings...")
def generate_embeddings_batched(sequences, batch_size=BATCH_SIZE):
    embeddings = []
    
    for i in tqdm(range(0, len(sequences), batch_size), desc="Processing batches"):
        batch_sequences = sequences[i:i + batch_size]
        
        # Tokenize batch
        tokenized = tokenizer(
            batch_sequences,
            return_tensors='pt',
            padding=True,
            max_length=MAX_LENGTH,
            truncation=True
        )
        
        # Move to device
        input_ids = tokenized['input_ids'].to(device)
        attention_mask = tokenized['attention_mask'].to(device)
        
        # Generate embeddings
        with torch.no_grad():
            outputs = embedding_model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = outputs.last_hidden_state
            
            # Mean pooling with attention mask
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            batch_embeddings = (sum_embeddings / sum_mask).cpu().numpy()
            
        embeddings.append(batch_embeddings)
    
    return np.vstack(embeddings)

embeddings = generate_embeddings_batched(filtered_sequences)
print(f"Embeddings shape: {embeddings.shape}")

# Create and save dataset
print("Creating dataset...")
data = {
    "sequence": filtered_sequences,
    "labels": filtered_labels,
    "embedding": embeddings
}
dataset = Dataset.from_dict(data)

output_path = '/scratch/pranamlab/sophtang/home/scoring/data/nonfouling'
print(f"Saving dataset to {output_path}...")
dataset.save_to_disk(output_path)

print(f"✓ Dataset saved successfully!")
print(f"  Total samples: {len(dataset)}")
print(f"  Embedding dimension: {embeddings.shape[1]}")
