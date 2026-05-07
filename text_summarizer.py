import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,  #Splits sentences into smaller pieces (tokens).,
    DataCollatorForSeq2Seq,  #This tool dynamically adds padding (zeros) to the shorter sequences in a batch so they all match the length of the longest sequence.(in a batch, not whole sentences)

    AutoModelForSeq2SeqLM, #This loads the actual architecture of the model.

    Seq2SeqTrainingArguments, #This is a simple configuration object where you define how the training should happen. You use it to set learning rate, batch size, epoch, outpur directory

    Seq2SeqTrainer, #This is the high-level API that ties everything together. Instead of writing complex loops to move data to the GPU and calculate gradients manually,
    #you just give the Trainer your model, arguments, and data. You then call .train(), and it handles the heavy lifting.
)
import evaluate

raw_datasets = load_dataset("xsum")

checkpoint = "facebook/bart-base"

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

def tokenize_function(example):
    model_inputs =  tokenizer(
        example["document"],
        truncation=True,max_length=256
    )
    labels = tokenizer(
        example["summary"],
        truncation=True,max_length=64
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs



tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)

data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer)

model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)

training_args = Seq2SeqTrainingArguments(
    output_dir = "test-trainer",
    eval_strategy = "epoch",
    learning_rate = 2e-5,
    per_device_train_batch_size = 8,
    per_device_eval_batch_size = 4,
    num_train_epochs = 6,
    weight_decay = 0.01,
    fp16=True,
    logging_strategy = "epoch",
    predict_with_generate=True, #very important. used to generate full sentence not only logits
    eval_accumulation_steps = 2, #This prevents your GPU from crashing during evaluation by moving results to the CPU periodically instead of keeping everything on the GPU until the very end.
    generation_max_length=128,
    generation_num_beams=2 
)


metric = evaluate.load("rouge") #Instead of Accuracy, you are using ROUGE (Recall-Oriented Understudy for Gisting Evaluation).
#This measures the overlap of n-grams (sequences of words) between the model's summary and the human summary

def compute_metrics(eval_preds):
    preds, labels = eval_preds

    # Replace -100 in predictions
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)

    # Replace -100 in labels
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    result = metric.compute(
        predictions=decoded_preds,
        references=decoded_labels
    )

    return result
small_train = tokenized_datasets["train"].select(range(4000))
small_eval = tokenized_datasets["validation"].select(range(500))

trainer = Seq2SeqTrainer(
    model = model,
    args = training_args,
    train_dataset = small_train,
    eval_dataset = small_eval,
    data_collator = data_collator,
    processing_class = tokenizer,
    compute_metrics = compute_metrics,

)

trainer.train()

result = trainer.evaluate()

print(result)

import torch.nn.functional as F

def summarize(text):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.to(device)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )
    inputs = {k:v.to(device) for k,v in inputs.items()}
    
    summary_ids = model.generate(      #It looks at your AI text and uses Beam Search (num_beams=4) to explore the most logical ways to condense it.
                                 #It will keep generating words until it thinks the summary is complete or it hits your max_new_tokens limit.
        inputs["input_ids"],
        max_new_tokens = 64,
        num_beams = 4,
        early_stopping = True
    )
    
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens = True)
    
    return summary

text = """
Artificial Intelligence is transforming industries by enabling machines to learn from data,
make decisions, and perform tasks that typically require human intelligence. It is widely used
in healthcare, finance, and transportation.
"""

result = summarize(text)
print(result)