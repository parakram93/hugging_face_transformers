# =========================
# 1. Imports
# =========================
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,  #Splits sentences into smaller pieces (tokens).,
    DataCollatorWithPadding,  #This tool dynamically adds padding (zeros) to the shorter sequences in a batch so they all match the length of the longest sequence.(in a batch, not whole sentences)

    AutoModelForSequenceClassification, #This loads the actual architecture of the model.

    TrainingArguments, #This is a simple configuration object where you define how the training should happen. You use it to set learning rate, batch size, epoch, outpur directory

    Trainer, #This is the high-level API that ties everything together. Instead of writing complex loops to move data to the GPU and calculate gradients manually,
    #you just give the Trainer your model, arguments, and data. You then call .train(), and it handles the heavy lifting.
)
import evaluate

raw_datasets = load_dataset("imdb")

checkpoint = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(checkpoint)

def tokenize_function(example):
    return tokenizer(
        example["text"],
        truncation=True,max_length=128
    )

tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)

training_args = TrainingArguments(
    output_dir = "test-trainer",
    eval_strategy = "epoch",
    learning_rate = 2e-5,
    per_device_train_batch_size = 32,
    per_device_eval_batch_size = 32,
    num_train_epochs = 8,
    weight_decay = 0.01,
    fp16=True,
    logging_strategy = "epoch",
    
)
split = tokenized_datasets["train"].train_test_split(test_size=0.2)
training_datasets = split["train"].shuffle().select(range(1000))
evaluation_datasets = split["test"]
metric = evaluate.load("accuracy")

def compute_metrics(eval_preds):
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)


trainer = Trainer(
    model = model,
    args = training_args,
    train_dataset = training_datasets,
    eval_dataset = evaluation_datasets,
    data_collator = data_collator,
    processing_class = tokenizer,
    compute_metrics = compute_metrics
)

trainer.train()

result = trainer.evaluate()

print(result)


import torch
import torch.nn.functional as F

def check_similarity(s1):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  inputs = tokenizer(s1,return_tensors = "pt", truncation = True)
  inputs = {k:v.to(device) for k,v in inputs.items()}
  model.to(device)
  outputs = model(**inputs)

  logits = outputs.logits

  probs = F.softmax(logits,dim= 1)

  pred = torch.argmax(probs,dim = 1).item()

  label = "Positive" if pred ==1 else "negative"

  return {
      "label" : label,
      "confidence " : probs.tolist()
  }

result = check_similarity(
    "The car is reliable but isnt fast",
    
)

print(result)





