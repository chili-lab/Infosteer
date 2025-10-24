import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
import numpy as np
from sklearn.model_selection import train_test_split
import wandb
import torch.nn.functional as F
import argparse
import deepspeed

# Add command line argument parsing
def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen model with entropy regularization")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                        help="Model name")
    parser.add_argument("--task", type=str, default="gsm8k", 
                        choices=["gsm8k", "squad", "mmlu", "hotpotqa", "commonsense"],
                        help="Task to train on")
    parser.add_argument("--output_dir", type=str, default="./output", 
                        help="Directory to save the model")
    parser.add_argument("--batch_size", type=int, default=4, 
                        help="Per device training batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-5, 
                        help="Learning rate")
    parser.add_argument("--entropy_weight", type=float, default=0.01,
                        help="Weight for entropy regularization")
    parser.add_argument("--wandb_project", type=str, default="qwen-if-finetuning",
                        help="WandB project name")
    parser.add_argument("--layer_group", type=str, default="all", choices=["early", "intermediate", "final", "all", "contrastive"],
                        help="Which layer group to apply entropy regularization to (early, intermediate, final, all, or contrastive)")
    parser.add_argument(
        "--trainer_type",
        type=str,
        default="entropy",
        choices=["entropy", "standard", "resuscitation"],
        help="Type of trainer to use: entropy (with regularization), standard (no regularization), or resuscitation",
    )
    parser.add_argument(
        "--resuscitation_percentile",
        type=float,
        default=1.0,
        help="Percentile of lowest activations to resuscitate (for resuscitation trainer)",
    )
    parser.add_argument("--use_deepspeed", action="store_true", 
                        help="Whether to use DeepSpeed for training large models")
    parser.add_argument("--deepspeed_config", type=str, default="ds_config.json",
                        help="Path to DeepSpeed configuration file")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Enable gradient checkpointing to save memory")
    parser.add_argument("--local_rank", type=int, default=-1, 
                        help="Local rank for distributed training on GPUs")
    parser.add_argument("--master_port", type=str, default="29500",
                        help="Master port for distributed training")
    return parser.parse_args()

# Parse arguments
args = parse_args()

# Create a more descriptive output directory and run name
model_short_name = args.model_name.split("/")[-1] if "/" in args.model_name else args.model_name

# Update run name based on trainer_type
if args.trainer_type == "entropy":
    trainer_info = f"entropy{args.entropy_weight}_{args.layer_group}layers"
elif args.trainer_type == "resuscitation":
    trainer_info = f"resuscitation{args.resuscitation_percentile}"
else:  # standard training
    trainer_info = "standard"

run_name = f"{model_short_name}_{args.task}_{trainer_info}"
args.output_dir = f"{args.output_dir}/{run_name}"

# Initialize wandb with auto-generated run name
wandb.init(project=args.wandb_project, name=run_name)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load model and tokenizer
model_name = args.model_name
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Add pad token for Llama models
if "llama" in model_name.lower():
    tokenizer.pad_token = tokenizer.eos_token
    print(f"Set pad_token to eos_token for Llama model: {tokenizer.pad_token}")

# Determine if we should use DeepSpeed based on model size
model_size_threshold = 7  # in billions
model_size = 0
if "7b" in model_name.lower() or "7B" in model_name:
    model_size = 7
elif "8b" in model_name.lower() or "8B" in model_name:
    model_size = 8
elif "9b" in model_name.lower() or "9B" in model_name:
    model_size = 9
elif "13b" in model_name.lower() or "13B" in model_name:
    model_size = 13
elif "70b" in model_name.lower() or "70B" in model_name:
    model_size = 70
# Add more size checks as needed

if model_size > model_size_threshold or args.use_deepspeed:
    print(f"Model size {model_size}B exceeds threshold of {model_size_threshold}B or DeepSpeed explicitly requested.")
    print("Loading model with DeepSpeed configuration.")
    use_deepspeed = True
else:
    use_deepspeed = False
    
# Load model with appropriate configuration
if args.gradient_checkpointing:
    print("Enabling gradient checkpointing to save memory")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    use_cache=not args.gradient_checkpointing,  # Disable KV cache when using gradient checkpointing
)

if args.gradient_checkpointing:
    model.gradient_checkpointing_enable()

# Only move model to device if not using DeepSpeed (DeepSpeed handles device placement)
if not use_deepspeed:
    model = model.to(device)

# Global lists to store entropies for different layer groups
early_entropies = []
intermediate_entropies = []
final_entropies = []

def calculate_entropy(activations):
    """Calculate entropy of activations after softmax normalization."""
    probs = torch.abs(activations) / (torch.sum(torch.abs(activations), dim=-1, keepdim=True) + 1e-10)
    entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
    return entropy.mean()

def get_hook(layer_idx, total_layers):
    """Hook function to capture MLP activations and assign entropy to the appropriate group."""
    def hook(module, input, output):
        global early_entropies, intermediate_entropies, final_entropies
        if hasattr(module, 'up_proj') and hasattr(module, 'gate_proj'):
            up_proj_output = module.up_proj(input[0])
            gate_proj_output = module.gate_proj(input[0])
            hadamard_product = up_proj_output * gate_proj_output
            entropy = calculate_entropy(hadamard_product)
            if layer_idx < total_layers // 3:
                early_entropies.append(entropy)
            elif layer_idx < 2 * (total_layers // 3):
                intermediate_entropies.append(entropy)
            else:
                final_entropies.append(entropy)
        return output
    return hook

# Register hooks to capture MLP activations and calculate entropy
if args.trainer_type == "entropy":
    print(f"Using entropy regularization for training on {args.layer_group} layers")
    mlp_modules = [(name, module) for name, module in model.named_modules() if "mlp" in name.lower()]
    total_layers = len(mlp_modules)
    print(f"Total MLP layers: {total_layers}")
    for idx, (name, module) in enumerate(mlp_modules):
        hook_fn = get_hook(idx, total_layers)
        module.register_forward_hook(hook_fn)
        print(f"Registered hook for {name} (layer {idx})")
else:
    print(f"Using {args.trainer_type} training without entropy regularization")

# Custom loss function that incorporates activation entropy
class EntropyRegularizedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        global early_entropies, intermediate_entropies, final_entropies
        # Reset entropy lists for each forward pass
        early_entropies = []
        intermediate_entropies = []
        final_entropies = []
        
        # Standard language modeling loss
        outputs = model(**inputs)
        standard_loss = outputs.loss
        
        # Calculate entropy loss based on layer_group
        if args.layer_group == "contrastive":
            early_entropy = torch.stack(early_entropies).mean() if early_entropies else torch.tensor(0.0, device=device)
            intermediate_entropy = torch.stack(intermediate_entropies).mean() if intermediate_entropies else torch.tensor(0.0, device=device)
            final_entropy = torch.stack(final_entropies).mean() if final_entropies else torch.tensor(0.0, device=device)
            entropy_loss = final_entropy - early_entropy
            print(f"Early entropy: {early_entropy.item():.4f}, Intermediate entropy: {intermediate_entropy.item():.4f}, Final entropy: {final_entropy.item():.4f}")
        else:
            if args.layer_group == "early":
                selected_entropies = early_entropies
            elif args.layer_group == "intermediate":
                selected_entropies = intermediate_entropies
            elif args.layer_group == "final":
                selected_entropies = final_entropies
            elif args.layer_group == "all":
                selected_entropies = early_entropies + intermediate_entropies + final_entropies
            entropy_loss = torch.stack(selected_entropies).mean() if selected_entropies else torch.tensor(0.0, device=device)
        
        # Print both loss terms
        print(f"Standard Loss: {standard_loss.item():.4f}, Entropy Loss: {entropy_loss.item():.4f}")
        loss = standard_loss + args.entropy_weight * entropy_loss
        
        # Log the losses
        wandb.log({
            "standard_loss": standard_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "train/loss": loss.item()
        })
        
        return (loss, outputs) if return_outputs else loss

class TopKResuscitationTrainer(Trainer):
    """Trainer that intervenes in the forward pass using hooks to perform top-k resuscitation."""
    
    def __init__(self, model, args, data_collator=None, train_dataset=None, eval_dataset=None,
                 tokenizer=None, model_init=None, compute_metrics=None, callbacks=None,
                 optimizers=(None, None), preprocess_logits_for_metrics=None, resuscitation_percentile=1.0):
        super().__init__(
            model=model, 
            args=args, 
            data_collator=data_collator, 
            train_dataset=train_dataset, 
            eval_dataset=eval_dataset,
            tokenizer=tokenizer, 
            model_init=model_init, 
            compute_metrics=compute_metrics, 
            callbacks=callbacks,
            optimizers=optimizers, 
            preprocess_logits_for_metrics=preprocess_logits_for_metrics
        )
        self.resuscitation_percentile = resuscitation_percentile
        self.hooks = []
        self._setup_hooks()
    
    def _setup_hooks(self):
        """Set up forward hooks for intervention on the input to down_proj."""
        for name, module in self.model.named_modules():
            if "mlp" in name and hasattr(module, "down_proj"):
                # Register pre-forward hook for down_proj to modify its input
                down_hook = module.down_proj.register_forward_pre_hook(
                    lambda m, inp, module_name=name: 
                    self._intervention_hook(m, inp, module_name)
                )
                self.hooks.append(down_hook)
                print(f"Registered resuscitation hook for {name} down_proj")
    
    def _intervention_hook(self, module, inputs, module_name):
        """Hook function that performs top-k resuscitation on activations going into down_proj."""
        # The input is a tuple, with the first element being the tensor we want to modify
        input_tensor = inputs[0]
        
        # Calculate the number of values to resuscitate based on percentile
        k = max(1, int(input_tensor.numel() * (self.resuscitation_percentile / 100.0)))
        
        # Find the k smallest absolute values (closest to zero)
        abs_input = torch.abs(input_tensor)
        _, indices = torch.topk(abs_input.view(-1), k, largest=False)
        
        # Calculate the average of all activation values
        avg_value = abs_input.mean()
        
        # Create a modified input by setting the k smallest values to the average
        modified_input = input_tensor.clone()
        modified_input.view(-1)[indices] = avg_value * 2
        
        # Log some statistics occasionally
        if torch.rand(1).item() < 0.01:  # Log roughly 1% of the time to avoid flooding
            wandb.log({
                f"resuscitation/num_modified": k,
                f"resuscitation/avg_value": avg_value.item(),
                f"resuscitation/min_abs_value": abs_input.min().item(),
                f"resuscitation/max_abs_value": abs_input.max().item(),
            })
        
        # Return the modified input as a tuple to match the expected format
        return (modified_input,)
    
    # def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    #     """
    #     Compute the loss for the model. This method explicitly accepts num_items_in_batch
    #     to match the Trainer's signature.
    #     """
    #     outputs = model(**inputs)
    #     loss = outputs.loss
        
    #     return (loss, outputs) if return_outputs else loss
    
    def __del__(self):
        """Clean up hooks when the trainer is deleted."""
        for hook in self.hooks:
            hook.remove()

# Load and prepare dataset based on task
def load_dataset_for_task(task_name):
    if task_name == "gsm8k":
        dataset = load_dataset("gsm8k", "main")
        train_val_data = dataset["train"]
        test_data = dataset["test"]
        format_func = lambda x: {
            "text": f"Question: {x['question']}\n\nAnswer: {x['answer']}"
        }
    
    elif task_name == "squad":
        dataset = load_dataset("squad")
        train_val_data = dataset["train"]
        test_data = dataset["validation"]  # SQuAD doesn't have a test set
        format_func = lambda x: {
            "text": f"Context: {x['context']}\nQuestion: {x['question']}\n\nAnswer: {x['answers']['text'][0]}"
        }
    
    elif task_name == "mmlu":
        dataset = load_dataset("cais/mmlu", "all")
        train_val_data = dataset["train"]
        test_data = dataset["test"]
        format_func = lambda x: {
            "text": f"Question: {x['question']}\nA: {x['choices'][0]}\nB: {x['choices'][1]}\nC: {x['choices'][2]}\nD: {x['choices'][3]}\n\nAnswer: {x['choices'][x['answer']]}"
        }
    
    elif task_name == "hotpotqa":
        dataset = load_dataset("hotpot_qa", "distractor")
        train_val_data = dataset["train"]
        test_data = dataset["validation"]  # HotpotQA doesn't have public test set
        format_func = lambda x: {
            "text": f"Context: {' '.join([c[0] for c in x['context']])}\nQuestion: {x['question']}\n\nAnswer: {x['answer']}"
        }
    
    elif task_name == "commonsense":
        # Load the commonsense dataset from the local JSON file
        dataset = load_dataset("json", data_files="/home/cd110/chili-theory/if-tuning/data/commonsense10k.json")
        
        # Split the dataset into train/val/test (since we have a single file)
        all_data = dataset["train"]
        
        # Use 80% for training, 10% for validation, 10% for testing
        train_size = int(0.8 * len(all_data))
        val_size = int(0.1 * len(all_data))
        
        train_val_data = all_data.select(range(train_size + val_size))
        test_data = all_data.select(range(train_size + val_size, len(all_data)))
        
        format_func = lambda x: {
            "text": f"Instruction: {x['instruction']}\nInput: {x['input']}\n\nOutput: {x['output']}"
        }
    
    return train_val_data, test_data, format_func

# Load dataset for the specified task
train_val_data, test_data, format_func = load_dataset_for_task(args.task)

# Split training set into train and validation
train_indices, val_indices = train_test_split(
    range(len(train_val_data)),
    test_size=0.1,
    random_state=42
)

train_dataset = train_val_data.select(train_indices)
val_dataset = train_val_data.select(val_indices)
test_dataset = test_data

print(f"Train size: {len(train_dataset)}")
print(f"Validation size: {len(val_dataset)}")
print(f"Test size: {len(test_dataset)}")

# Apply formatting
train_dataset = train_dataset.map(format_func)
val_dataset = val_dataset.map(format_func)
test_dataset = test_dataset.map(format_func)

# Tokenize the datasets
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )

# Get the columns to remove (all columns except those needed for training)
columns_to_remove = [col for col in train_dataset.column_names if col != "text"]

tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=columns_to_remove)
tokenized_val = val_dataset.map(tokenize_function, batched=True, remove_columns=columns_to_remove)

# Data collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# Training arguments
output_dir = args.output_dir
training_args = TrainingArguments(
    output_dir=output_dir,
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=16,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=1,
    learning_rate=args.learning_rate,
    weight_decay=0.01,
    warmup_steps=100,
    logging_dir="./logs",
    logging_steps=10,
    bf16=True,
    report_to=["wandb"],
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    # DeepSpeed configuration
    deepspeed=args.deepspeed_config if use_deepspeed else None,
    gradient_checkpointing=args.gradient_checkpointing,
)

# Create the appropriate trainer based on user choice
if args.trainer_type == "entropy":
    trainer = EntropyRegularizedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=data_collator,
    )
elif args.trainer_type == "standard":
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=data_collator,
    )
elif args.trainer_type == "resuscitation":
    trainer = TopKResuscitationTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=None,
        resuscitation_percentile=args.resuscitation_percentile,
    )

# Train the model
trainer.train()

model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

if not use_deepspeed:
    wandb.save(f"{output_dir}/*")

print("Training completed and model saved!")


# Finish wandb run when done
wandb.finish()