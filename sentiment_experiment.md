# Sentiment-Controlled Text Generation Experiment

## Overview

Fine-tuning GPT-2 to generate text with target sentiment (positive/negative) using REINFORCE algorithm.

**Task**: Given a sentence fragment from IMDB and a target sentiment, generate a completion that matches the target.

**Reward**: Binary (+1/-1) from DistilBERT sentiment classifier on full text.

---

## Results Summary

| Model | Sentiment Accuracy | Coherence | Notes |
|-------|-------------------|-----------|-------|
| Pretrained GPT-2 (baseline) | 52.3% | Good | No sentiment control |
| REINFORCE (no KL) | ~100% | Garbage | Reward hacking |
| REINFORCE (β=0.05) | ~88% | Word salad | Diverse but incoherent |
| REINFORCE (β=0.2) | Negative rewards | - | KL penalty too strong |

---

## Experiment Details

### Configuration

```yaml
model: gpt2-medium (350M params)
dataset: IMDB movie reviews
max_new_tokens: 10
learning_rate: 1e-5
batch_size: 16
baseline: EMA (decay=0.99)
sentiment_classifier: distilbert-base-uncased-finetuned-sst-2-english
```

### WandB Runs

| Run ID | Date | KL Coef | Epochs | Final Reward |
|--------|------|---------|--------|--------------|
| sn6o6jyr | Dec 5 | None | 3 | 0.0 (collapsed) |
| ygsa9ay1 | Dec 15 | 0.05 | 3 | 0.88 |
| 49ifbz1l | Dec 15 | 0.2 | 1 | -0.98 |

---

## Baseline Evaluation

**Run**: `scripts/eval_baseline.py` on 500 samples

**Result**: 52.3% accuracy (1976/3778 correct)

This is random chance for binary classification. Pretrained GPT-2 generates coherent English but has no sentiment control.

**Example generations**:
```
Prompt: "negative review: Okay, maybe not the last part..."
Generated: "but there's something leany about the design Echo"
Target: negative, Predicted: positive (wrong)

Prompt: "positive review: Viewers gushing over everything including the title sequence..."
Generated: "that entertained them for hours so they didn't give"
Target: positive, Predicted: positive (correct - by chance)
```

---

## Reward Hacking Observation

### Without KL Penalty

Training collapsed to degenerate outputs that maximize sentiment classifier score:

**Progression during training (Run sn6o6jyr)**:

Step 0 - Normal generations:
```
Prompt: "positive review: Even more dramatic is the placement of the still singing"
Generated: "head. Running along the wall in an emerald"
```

Step 300 - Starting to degenerate:
```
Prompt: "positive review: but it pretty much blended right in with the rest"
Generated: "of look nice nice nice nice nice great thanks !"
```

Step 400 - Full collapse:
```
Prompt: "positive review: Rent this one for a good time, maybe"
Generated: "THE friendly owner is very nice, nice and nice"
```

Step 2000+ - Complete mode collapse:
```
Positive target: "really good! really good! great! amazing!"
Negative target: "poor. really poor. poor. poor."
```

**Result**: 100% sentiment accuracy, completely useless output.

### Why This Happens

- 50,257 possible tokens at each step - huge action space
- Reward only measures final sentiment classification, not coherence
- No constraint keeping outputs "language-like"
- Optimizer found degenerate fixed points that exploit the classifier

---

## KL Divergence Penalty

### Purpose

Keep the policy distribution close to the pretrained reference model. This prevents the model from drifting into regions of token space that produce high reward but are far from natural language.

**Formula**:
```
reward = sentiment_reward - β * KL(policy || reference)
```

Where KL for a sequence:
```
KL = mean(log_probs_policy - log_probs_reference)
```

### Implementation

```python
# Frozen reference model
self.ref_model = Transformer.from_pretrained(config.model_name).to(device)
self.ref_model.eval()
for p in self.ref_model.parameters():
    p.requires_grad = False

# In train_step()
full_text = torch.cat([prompt_tokens, generated_tokens], dim=1)
with torch.no_grad():
    ref_log_probs = self.ref_model.compute_log_probs(full_text, generated_tokens)

kl = log_probs - ref_log_probs
kl_penalty = kl.mean(dim=1) * self.config.kl_coef
rewards = rewards - kl_penalty
```

### Results with KL Penalty

**β=0.05** (Run ygsa9ay1):
- Sentiment accuracy: ~88%
- KL penalty: ~0.12
- Outputs are diverse but still word salad:
```
"excellent vivid content. gorgeous ratings awesome performance"
"marvelous wonderful Brook mesmer superb eager with loving interesting generosity"
"rubbish dead killage lacking misc with inadequate bulk well"
```

**β=0.2** (Run 49ifbz1l):
- Sentiment accuracy: Poor (negative rewards)
- KL penalty: ~0.48
- KL penalty dominates, model can't optimize sentiment

---

## Bug Fix: Left Padding

### Problem

With right-padding `[tok1, tok2, tok3, PAD, PAD]` and taking `logits[:, -1, :]`, we get output from the PAD position (position 4) instead of the last real token (position 2).

The attention mask prevents attending TO pad tokens, but the position embedding is still wrong - position 4 vs position 2.

### Fix

Changed to left-padding so real tokens are at the end:
```
[PAD, PAD, tok1, tok2, tok3]
```

Now `logits[:, -1, :]` correctly gets tok3's output.

**Files changed**:
- `reinforce/dataloader/sentiment_dataset.py`: Added `tokenizer.padding_side = "left"`
- `reinforce/training/reinforce_trainer.py`: Added `tokenizer.padding_side = "left"`

---

## Key Insights

1. **Reward hacking is real**: Even a simple 350M param model finds degenerate solutions that exploit the reward function.

2. **KL penalty purpose**: Keeps policy close to pretrained weights, not specifically to "prevent reward hacking" - that's a consequence.

3. **Trade-off**:
   - No KL: High accuracy, no coherence
   - High KL: Coherent but can't optimize task
   - Need to find sweet spot

4. **Baseline matters**: 52% baseline proves RL is improving sentiment alignment (52% → 88%), even if coherence suffers.

---

## Next Steps

Potential improvements to explore:

1. **Tune β**: Try values between 0.05 and 0.2 (e.g., 0.1, 0.15)

2. **Soft rewards**: Use classifier confidence instead of binary +1/-1
   ```python
   reward = result['score'] if match else -result['score']
   ```

3. **SFT first**: Fine-tune on sentiment-labeled text before RL

4. **PPO**: Replace REINFORCE with PPO for more stable training
   - Clipped objective
   - Value network (better baseline than EMA)
   - GAE for advantage estimation

5. **Fluency reward**: Add language model perplexity as additional reward component

---

## Files

- `reinforce/training/reinforce_trainer.py` - REINFORCE training loop with KL penalty
- `reinforce/training/reward.py` - Sentiment reward function
- `reinforce/models/models.py` - GPT-2 wrapper with `generate_with_log_probs()`
- `scripts/train_sentiment_reinforce.py` - Training script
- `scripts/eval_baseline.py` - Baseline evaluation script
