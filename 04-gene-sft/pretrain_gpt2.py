# import os

# # set environment variables
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# # print environment variables to confirm successful setup
# print(os.environ.get('HF_ENDPOINT'))
import subprocess
import os
# set autodl general region proxy
result = subprocess.run('bash -c "source /etc/network_turbo && env | grep proxy"', shell=True, capture_output=True, text=True)
output = result.stdout
for line in output.splitlines():
    if '=' in line:
        var, value = line.split('=', 1)
        os.environ[var] = value



import math
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset
from datasets import load_dataset
import evaluate
import numpy as np
from transformers import AutoTokenizer,AutoConfig


# load OpenWebText dataset
dataset = load_dataset("text", data_files="../01-data_env/data/dna_1g.txt")["train"].train_test_split(test_size=0.01, shuffle=True)

# define max input length
max_length = 256


# data preprocessing
def preprocess_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=max_length)



# initialize GPT-2 tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2_tokenizer")
tokenized_dataset = dataset.map(preprocess_function, batched=True, num_proc=5)

# create a data collector for dynamic padding and masking
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=False
)



# load and adjust GPT-2 configuration
config = AutoConfig.from_pretrained(
    "gpt2",  # load GPT-2 default configuration
    vocab_size=len(tokenizer),  # update vocabulary size to custom tokenizer vocabulary size
    n_ctx=max_length,  # max context length (sequence length)
    n_positions=max_length,  # max position encoding length, usually consistent with n_ctx
)

# initialize GPT-2 model
model = GPT2LMHeadModel(config)

# define training parameters
training_args = TrainingArguments(
    output_dir="./gpt2-small",
    overwrite_output_dir=True,
    num_train_epochs=5,
    per_device_train_batch_size=64,
    save_steps=10000,
    save_total_limit=2,
    logging_dir="./logs",
    logging_steps=20000,
    evaluation_strategy="steps",
    eval_steps=10000,
    learning_rate=5e-5,
    warmup_steps=500,
    weight_decay=0.01,
    fp16=True,  # enable mixed precision training
    #deepspeed="ds_zero2_no_offload.json"  
)


# initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# start training
trainer.train()


# evaluate perplexity
eval_results = trainer.evaluate()
perplexity = math.exp(eval_results["eval_loss"])
print(f"Perplexity: {perplexity}")



out_model_path = "gpt2-small-gene-openweb"
trainer.save_model(out_model_path)
tokenizer.save_pretrained(out_model_path)