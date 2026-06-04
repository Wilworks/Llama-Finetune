import os
from datasets import load_dataset

def format_conversation(example):
    """
    Formats the conversation dialogue list into a single text block.
    Expected structure of example['dialogue'] is a list of turns,
    where each turn is a dictionary representing the speaker and text.
    """
    if isinstance(example.get("dialogue"), list):
        dialogue_text = []
        for turn in example["dialogue"]:
            if isinstance(turn, dict) and len(turn) > 0:
                # Get the text content of the turn (the value)
                dialogue_text.append(list(turn.values())[0])
        return {"text": "\n".join(dialogue_text)}
    return {"text": example.get("dialogue", "")}

def load_and_preprocess_dataset(dataset_path, tokenizer, max_length=256):
    """
    Loads a JSONL dataset, applies conversation formatting,
    tokenizes the text, and splits it into train/validation sets.
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset file '{dataset_path}' not found. Please provide a valid JSONL file."
        )

    print(f"Loading raw dataset from {dataset_path}...")
    raw_dataset = load_dataset("json", data_files=dataset_path)

    print("Formatting conversational turns...")
    processed_dataset = raw_dataset.map(format_conversation)

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length
        )

    print("Tokenizing dialogue datasets...")
    tokenized_dataset = processed_dataset.map(tokenize_function, batched=True)

    # Retain only necessary columns for the trainer
    cols_to_remove = [
        col for col in tokenized_dataset["train"].column_names
        if col not in ["input_ids", "attention_mask"]
    ]
    tokenized_dataset = tokenized_dataset.remove_columns(cols_to_remove)

    # Split into train/validation datasets
    split_dataset = tokenized_dataset["train"].train_test_split(test_size=0.05)
    
    return split_dataset["train"], split_dataset["test"]
