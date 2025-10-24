import re

def is_float(element: any) -> bool:
    #If you expect None to be passed:
    if element is None: 
        return False
    try:
        float(element)
        return True
    except ValueError:
        return False
        
def extract_answer_number(sentence: str) -> float:
    """
    To ensure a fair comparison, we follow:
    https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/evaluate.py
    """
    sentence = sentence.replace(',', '')
    pred = [s for s in re.findall(r'-?\d+\.?\d*', sentence)]
    if not pred:
        return float('inf')
    pred_answer = float(pred[-1])
    if isinstance(pred_answer, str):
        try:
            pred_answer = float(pred_answer)
        except ValueError as e:
            pred_answer = float('inf')
    return pred_answer


def extract_answer_letter(sentence: str) -> str:
    """
    To ensure a fair comparison, we follow:
    https://github.com/AGI-Edgerunners/LLM-Adapters/blob/main/evaluate.py

    Note that it becomes ambiguous whether to extract the
    first letter or the last letter. Either way may lead
    to inaccurately assess the model performance. 

    We choose to follow the LLM-Adaptor repo, but leave this note
    for future research to explore the impact of this.
    """
    sentence_ = sentence.strip()
    pred_answers = re.findall(r'A|B|C|D|E', sentence_)
    if pred_answers:
        if not pred_answers:
            return ''
        return pred_answers[0]
    else:
        return ''
        
        
def extract_output(pred, trigger=''):
    if not trigger:
        return pred
    # for causallm only, use special trigger to detect new tokens.
    # if cannot find trigger --> generation is too long; default to empty generation
    start = pred.find(trigger)
    if start < 0:
        return ''
    output = pred[start+len(trigger):].lstrip() # left strip any whitespaces
    return output

def compute_gsm8k_metrics(predictions, references):
    """
    Compute metrics for GSM8K and similar math benchmarks.
    
    Args:
        predictions: List of model predictions (strings)
        references: List of reference answers (strings or numbers)
        
    Returns:
        Dictionary with accuracy metrics
    """
    correct = 0
    total = 0
    
    for pred, ref in zip(predictions, references):
        # Extract numerical answer from prediction
        pred_answer = extract_answer_number(pred)
        
        # Handle reference answer
        if isinstance(ref, str):
            ref_answer = extract_answer_number(ref)
        elif is_float(ref):
            ref_answer = float(ref)
        else:
            ref_answer = float('inf')
        
        # Check if answers match
        if abs(pred_answer - ref_answer) < 1e-6:  # Allow for small floating point differences
            correct += 1
        total += 1
    
    # Calculate accuracy
    accuracy = correct / total if total > 0 else 0.0
    
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total
    }

def compute_multiple_choice_metrics(predictions, references):
    """
    Compute metrics for multiple choice questions.
    
    Args:
        predictions: List of model predictions (strings)
        references: List of reference answers (strings with letters A-E)
        
    Returns:
        Dictionary with accuracy metrics
    """
    correct = 0
    total = 0
    
    for pred, ref in zip(predictions, references):
        # Extract letter answer from prediction
        pred_answer = extract_answer_letter(pred)
        
        # Handle reference answer (assuming it's already a letter or in a format containing the letter)
        if isinstance(ref, str):
            ref_letters = re.findall(r'A|B|C|D|E', ref)
            ref_answer = ref_letters[0] if ref_letters else ''
        else:
            ref_answer = ''
        
        # Check if answers match
        if pred_answer and ref_answer and pred_answer == ref_answer:
            correct += 1
        total += 1
    
    # Calculate accuracy
    accuracy = correct / total if total > 0 else 0.0
    
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total
    }

def compute_metrics(predictions, references, task_type='math', trigger=''):
    """
    Main function to compute metrics based on task type.
    
    Args:
        predictions: List of model predictions
        references: List of reference answers
        task_type: Type of task ('math' or 'multiple_choice')
        trigger: Optional trigger string to extract output
        
    Returns:
        Dictionary with metrics
    """
    # Process predictions if trigger is provided
    if trigger:
        predictions = [extract_output(pred, trigger) for pred in predictions]
    
    # Compute metrics based on task type
    if task_type == 'math':
        return compute_gsm8k_metrics(predictions, references)
    elif task_type == 'multiple_choice':
        return compute_multiple_choice_metrics(predictions, references)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")