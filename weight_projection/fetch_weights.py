import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6"
import torch
from transformers import AutoModelForCausalLM
from tqdm import tqdm

def fetch_and_save_weights(model_name, output_dir):
    """
    Fetch down projection weights from a model and save them locally.
    
    Args:
        model_name: HuggingFace model name
        output_dir: Directory to save weights
    """
    print(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract down projection weights
    down_proj_weights = {}
    
    for name, param in tqdm(model.named_parameters(), desc="Extracting weights"):
        if "down_proj" in name:
            down_proj_weights[name] = param.detach().cpu()
            print(f"{name} shape: {param.shape}")
    
    # Save weights
    output_path = os.path.join(output_dir, f"{model_name.replace('/', '_')}_down_proj.pt")
    torch.save(down_proj_weights, output_path)
    print(f"Saved down projection weights to {output_path}")
    
    # Free up memory
    del model
    torch.cuda.empty_cache()

def main():
    # Define model pool
    model_pool = [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct"
    ]
    
    # Define output directory
    output_dir = "saved_weights"
    
    # Fetch and save weights for each model
    for model_name in model_pool:
        fetch_and_save_weights(model_name, output_dir)
    
    print("All weights fetched and saved successfully!")

if __name__ == "__main__":
    main()
