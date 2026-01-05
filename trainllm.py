# ================================
# IMPORT LIBRARIES
# ================================

import torch
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    TextDataset,
    DataCollatorForLanguageModeling
)

# ================================
# LOAD TOKENIZER & MODEL
# ================================

# Load GPT-2 tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")

# GPT-2 does not have a pad token by default
tokenizer.pad_token = tokenizer.eos_token

# Load pretrained GPT-2 model

model = GPT2LMHeadModel.from_pretrained("distilgpt2")

# ================================
# LOAD DATASET
# ================================

def load_dataset(file_path, tokenizer):
    """
    Converts text file into tokens for training
    """
    return TextDataset(
        tokenizer=tokenizer,
        file_path=file_path,
        block_size=32
    )


dataset = load_dataset("data.txt", tokenizer)

# ================================
# DATA COLLATOR
# ================================

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# ================================
# TRAINING CONFIGURATION
# ================================

training_args = TrainingArguments(
    output_dir="./my_llm",
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    save_steps=500,
    save_total_limit=2,
    logging_steps=50,
    fp16=False
)

# ================================
# TRAINER
# ================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator

)

# ================================
# START TRAINING
# ================================

trainer.train()

# ================================
# SAVE MODEL
# ================================

model.save_pretrained("./my_llm")
tokenizer.save_pretrained("./my_llm")

print("✅ Training completed and model saved!")
