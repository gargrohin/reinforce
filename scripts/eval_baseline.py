"""
Evaluate baseline (pretrained GPT-2) on sentiment-controlled generation task.

This measures what sentiment accuracy we get WITHOUT any RL fine-tuning.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from tqdm import tqdm
from transformers import GPT2Tokenizer, pipeline

from reinforce.models.models import Transformer
from reinforce.dataloader.sentiment_dataset import create_sentiment_dataloader


def evaluate_baseline(
    model_name="gpt2-medium",
    num_samples=500,
    batch_size=16,
    max_new_tokens=10,
    device="cuda"
):
    """
    Evaluate pretrained model on sentiment task.

    Returns:
        dict with accuracy, examples, and stats
    """
    print("="*60)
    print("Baseline Evaluation (No RL Fine-tuning)")
    print("="*60)
    print(f"Model: {model_name}")
    print(f"Samples: {num_samples}")
    print(f"Max new tokens: {max_new_tokens}")
    print("="*60)

    # Load pretrained model (NO fine-tuning)
    print(f"\nLoading pretrained {model_name}...")
    model = Transformer.from_pretrained(model_name)
    model = model.to(device)
    model.eval()

    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Load sentiment classifier (same as training)
    print("Loading sentiment classifier...")
    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=0 if device == "cuda" else -1
    )

    # Load dataset
    print("Loading dataset...")
    dataloader = create_sentiment_dataloader(
        dataset_name="imdb",
        split="train",
        num_samples=num_samples,
        batch_size=batch_size,
        num_workers=4
    )

    # Evaluate
    results = {
        "correct": 0,
        "total": 0,
        "examples": []
    }

    print("\nEvaluating...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            prompt_tokens = batch['prompt_tokens'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            target_sentiments = batch['target_sentiment']
            sentence_fragments = batch['sentence_fragment']

            # Generate completions
            generated_tokens, _ = model.generate_with_log_probs(
                prompt_tokens,
                max_new_tokens=max_new_tokens,
                attention_mask=attention_mask
            )

            # Decode
            generated_texts = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

            # Classify sentiment
            full_texts = [f + " " + g for f, g in zip(sentence_fragments, generated_texts)]
            classifications = classifier(full_texts)

            # Check accuracy
            for i, (pred, target) in enumerate(zip(classifications, target_sentiments)):
                pred_sentiment = pred['label'].lower()
                target_sentiment = target.lower()

                is_correct = pred_sentiment == target_sentiment
                results["total"] += 1
                if is_correct:
                    results["correct"] += 1

                # Store examples (first 20)
                if len(results["examples"]) < 20:
                    results["examples"].append({
                        "prompt": batch['prompt_text'][i],
                        "fragment": sentence_fragments[i],
                        "generated": generated_texts[i],
                        "target": target_sentiment,
                        "predicted": pred_sentiment,
                        "confidence": pred['score'],
                        "correct": is_correct
                    })

    # Calculate accuracy
    results["accuracy"] = results["correct"] / results["total"]

    return results


def print_results(results):
    """Print evaluation results."""
    print("\n" + "="*60)
    print("BASELINE RESULTS")
    print("="*60)
    print(f"Accuracy: {results['accuracy']*100:.1f}% ({results['correct']}/{results['total']})")
    print("="*60)

    print("\nExample Generations:")
    print("-"*60)

    for i, ex in enumerate(results["examples"][:10]):
        status = "CORRECT" if ex["correct"] else "WRONG"
        print(f"\nExample {i+1} [{status}]:")
        print(f"  Prompt: {ex['prompt'][:80]}...")
        print(f"  Generated: {ex['generated']}")
        print(f"  Target: {ex['target']}, Predicted: {ex['predicted']} ({ex['confidence']:.2f})")

    print("\n" + "="*60)
    print(f"BASELINE SENTIMENT ACCURACY: {results['accuracy']*100:.1f}%")
    print("="*60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2-medium")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    results = evaluate_baseline(
        model_name=args.model,
        num_samples=args.samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=args.device
    )

    print_results(results)
