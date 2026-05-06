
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

# =========================
# 2. Load Dataset
# =========================
raw_datasets = load_dataset("glue", "mrpc")

# =========================
# 3. Load Tokenizer
# =========================
checkpoint = "bert-base-uncased"  #here, bert refers to the bert architecture, base refers to the basic model, uncased means i doesnt care about the capitilization.
# checkpointing is the core of transfer learning, and instead of training the model again, we download the model that already understands grammar, contaxt and meaning.

tokenizer = AutoTokenizer.from_pretrained(checkpoint)

# =========================
# 4. Tokenization Function
# =========================
def tokenize_function(example):
    return tokenizer(
        example["sentence1"],
        example["sentence2"],
        truncation=True
    )

# =========================
# 5. Apply Tokenization
# =========================
tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)

# =========================
# 6. Data Collator (Dynamic Padding)
# =========================
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# =========================
# 7. Load Model
# =========================
model = AutoModelForSequenceClassification.from_pretrained(       #This tells the library to go to the Hugging Face Hub, find the "bert-base-uncased" files, and load the pre-trained weights.
    checkpoint,
    num_labels=2
)

# =========================
# 8. Training Arguments.:>   While the Trainer is the engine, TrainingArguments is the set of knobs and dials you turn to control how that engine runs.
# =========================
training_args = TrainingArguments(
    output_dir="test-trainer",  # This is the save location. The model will periodically save "checkpoints" (its current state) into a folder named test-trainer.
    eval_strategy="epoch",      # evaluate every epoch
    learning_rate=2e-5,
    per_device_train_batch_size=8, 
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,  #t slightly shrinks the model's weights during training to prevent any single connection from becoming too "strong" or biased.
)

# =========================
# 9. Metrics Function :> While the model is training, it needs a way to tell you how well it's actually doing in human-readable terms (like Accuracy or F1 score) rather than just raw mathematical "Loss."
# =========================
metric = evaluate.load("glue", "mrpc") #loads the metrics

def compute_metrics(eval_preds): # eval_preds is like a in built function, and contains tuples (predictions, label_ids). You don’t define it. The Hugging Face Transformers Trainer automatically creates it

#Logits = raw output scores from the model (before probabilities). 
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1) #takes position of max logit
    return metric.compute(predictions=predictions, references=labels) #predictions vs true labels . example: predictions = [1, 0, 1], labels      = [1, 1, 1]. accuracy = 2/3


# =========================
# 10. Trainer
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

# =========================
# 11. Train
# =========================
trainer.train()

# =========================
# 12. Evaluate
# =========================
results = trainer.evaluate()
print(results)



import torch
import torch.nn.functional as F

def check_similarity(s1,s2):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  inputs = tokenizer(s1,s2,return_tensors = "pt", truncation = True)
  inputs = {k: v.to(device) for k, v in inputs.items()}
  model.to(device)
  outputs = model(**inputs)

  logits = outputs.logits

  probs = F.softmax(logits,dim= 1)

  pred = torch.argmax(probs,dim = 1).item()

  label = "Equivalent" if pred ==1 else "not equivalent"

  return {
      "label" : label,
      "confidence " : probs.tolist()
  }

result = check_similarity(
    "The car is fast",
    "The vehicle is quick"
)

print(result)