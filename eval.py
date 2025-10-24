import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import json
import argparse
from vllm import LLM, SamplingParams
from datasets import load_dataset
from compute_metrics import compute_metrics
import torch

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a finetuned model on a dataset")
    parser.add_argument("--model_path", type=str, default="/home/cd110/chili-theory/if-tuning/qwen-gsm8k-finetuned",
                        help="Path to the finetuned model")
    parser.add_argument("--dataset", type=str, default="gsm8k", 
                        help="Dataset to evaluate on (e.g., gsm8k)")
    parser.add_argument("--split", type=str, default="test",
                        help="Dataset split to evaluate on")
    parser.add_argument("--task_type", type=str, default="math",
                        help="Task type for metric computation (math or multiple_choice)")
    parser.add_argument("--output_file", type=str, default="./result/evaluation_results.json",
                        help="Path to save evaluation results")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for inference")
    parser.add_argument("--max_tokens", type=int, default=512,
                        help="Maximum number of tokens to generate")
    parser.add_argument("--tensor_parallel_size", type=int, default=1,
                        help="Number of GPUs to use for tensor parallelism")
    return parser.parse_args()

def load_test_data(dataset_name, split):
    """Load test dataset based on dataset name"""
    if dataset_name == "gsm8k":
        dataset = load_dataset("gsm8k", "main", split=split)
        # Format questions and extract answers
        questions = [item["question"] for item in dataset]
        references = [item["answer"].split("####")[-1].strip() for item in dataset]
        return questions, references
    elif dataset_name in ["addsub", "mawps", "multiarith", "singleeq", "svamp"]:
        # Map dataset names to file paths
        dataset_paths = {
            "addsub": "/home/cd110/Representation-Editing/pyreft/examples/loreft/dataset/AddSub/test.json",
            "mawps": "/home/cd110/Representation-Editing/pyreft/examples/loreft/dataset/mawps/test.json",
            "multiarith": "/home/cd110/Representation-Editing/pyreft/examples/loreft/dataset/MultiArith/test.json",
            "singleeq": "/home/cd110/Representation-Editing/pyreft/examples/loreft/dataset/SingleEq/test.json",
            "svamp": "/home/cd110/Representation-Editing/pyreft/examples/loreft/dataset/SVAMP/test.json"
        }
        
        # Load the JSON file
        with open(dataset_paths[dataset_name], 'r') as f:
            data = json.load(f)
        
        # Extract questions and answers
        questions = [item["instruction"] for item in data]
        references = [item["answer"] for item in data]
        return questions, references
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

def main():
    args = parse_args()
    
    print(f"Loading model from {args.model_path}...")
    # Initialize vLLM model
    model = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
        dtype="auto"
    )
    
    # Set up sampling parameters
    sampling_params = SamplingParams(
        temperature=0.0,  # Use greedy decoding
        max_tokens=args.max_tokens,
        stop=["</s>", "<|endoftext|>", "<|im_end|>", "Question","####"]  # Common stop tokens
    )
    
    # Extract model name from path (last part after slash)
    model_name = args.model_path.split("/")[-1]
    
    # Modify output file to include model name
    output_dir = os.path.dirname(args.output_file)
    os.makedirs(output_dir, exist_ok=True)
    output_filename = f"{model_name}_{os.path.basename(args.output_file)}"
    output_path = os.path.join(output_dir, output_filename)
    
    results_dict = {
        "model": args.model_path,
        "dataset": "all_math",
        "split": args.split,
        "metrics": {},
        "config": vars(args)
    }
    
    # Evaluate on all math datasets
    all_metrics = {}
    datasets = ["gsm8k", "addsub", "mawps", "multiarith", "singleeq", "svamp"]
    
    for dataset_name in datasets:
        print(f"Evaluating on {dataset_name}...")
        questions, references = load_test_data(dataset_name, args.split)
        
        # Run inference
        prompts = []
        for question in questions:
            prompt = f"Question: {question}\nAnswer:"
            prompts.append(prompt)
        
        # Run batch inference using vLLM
        print(f"Running inference on {len(prompts)} examples...")
        outputs = []
        results = model.generate(prompts, sampling_params)
        
        for result in results:
            generated_text = result.outputs[0].text
            outputs.append(generated_text)
        
        # Compute metrics
        print(f"Computing metrics for {dataset_name}...")
        metrics = compute_metrics(outputs, references, task_type=args.task_type)
        all_metrics[dataset_name] = metrics
        print(f"Results for {dataset_name}: {metrics}")
    
    # Calculate average accuracy across all datasets
    avg_accuracy = sum(metrics.get("accuracy", 0) for metrics in all_metrics.values()) / len(all_metrics)
    all_metrics["average"] = {"accuracy": avg_accuracy}
    
    results_dict["metrics"] = all_metrics
    
    # Save results to file
    with open(output_path, "w") as f:
        json.dump(results_dict, f, indent=2)
    
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    main()
