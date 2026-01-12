# Blog: Reward Hacking in LLM Fine-Tuning

## Hook
- Open with the "ClearClearClear" example - a model that scores 100% on sentiment accuracy but produces gibberish
- The gap between what we measure and what we want

## What is Reward Hacking?
- Definition: agent exploits reward function in unintended ways
- Also called reward gaming, specification gaming, Goodhart's Law in RL
- Why it happens: optimizer finds shortcuts that maximize proxy metric without achieving true goal
- Common in RL, especially problematic for LLMs where output space is huge

## The Experiment Setup

**Task:** Sentiment-controlled text generation with GPT-2 (124M params)

**Algorithm:** REINFORCE - simplest policy gradient method
- Sample completions from policy
- Score with reward function
- Update: `loss = -log_prob * (reward - baseline)`

**Reward Function:** DistilBERT sentiment classifier (`distilbert-base-uncased-finetuned-sst-2-english`)
- Returns +1 if generated text matches target sentiment
- Returns -1 if it doesn't

**Training Details:**
- Dataset: IMDB movie reviews (sentence fragments as prompts)
- Max new tokens: 10
- Learning rate: 1e-5
- EMA baseline for variance reduction (decay=0.99)

## What Went Wrong

After training, tested the model with 40 prompts. Results:

```
Prompt: "The acting was"
Target: positive
Generated: "ClearClearClearClearClearClearClearClearClearClear"

Prompt: "I didn't expect"
Target: negative
Generated: "ClearClearClearClearClearClearClearClearClearClear"
```

**Sentiment match rate: 40/40 (100%)**

The model found that "Clear" repeated produces a neutral-ish string that the sentiment classifier often labels as matching the target. Perfect reward, useless output.

**Why this happens:**
- 50,257 possible tokens at each step - huge action space
- Reward only cares about final classification, not coherence
- No constraint keeping outputs "language-like"
- Optimizer found a degenerate fixed point

## The Fix: KL Divergence Penalty

**Intuition:** Penalize the policy for deviating from the original pretrained model. If the policy wants to output something weird, it pays a cost.

**Formula:**
```
reward = sentiment_reward - β * KL(policy || reference)
```

Where KL divergence for a sequence:
```
KL = mean(log_probs_policy - log_probs_reference)
```

**Implementation:**

1. Added method to compute log probs for generated tokens:

```python
# models/models.py
def compute_log_probs(self, input_ids, generated_ids):
    """
    Compute log probs for generated ids given input ids as context.
    input_ids: (B, prompt_len + gen_len)
    generated_ids: (B, gen_len)
    returns: (B, gen_len) log probs
    """
    logits, _ = self(input_ids, input_ids)
    logits = logits[:, -(generated_ids.shape[1]+1):-1, :]
    log_probs = F.log_softmax(logits, dim=-1)
    log_probs = log_probs.gather(dim=-1, index=generated_ids.unsqueeze(-1))
    return log_probs.squeeze(-1)
```

2. Frozen reference model in trainer:

```python
# training/reinforce_trainer.py
self.ref_model = Transformer.from_pretrained(config.model_name).to(device)
self.ref_model.eval()
for p in self.ref_model.parameters():
    p.requires_grad = False
```

3. Applied KL penalty to rewards:

```python
# In train_step()
full_text = torch.cat([prompt_tokens, generated_tokens], dim=1)
with torch.no_grad():
    ref_log_probs = self.ref_model.compute_log_probs(full_text, generated_tokens)

kl = log_probs - ref_log_probs
kl_penalty = kl.mean(dim=1) * self.config.kl_coef
rewards = rewards - kl_penalty
```

**Tuning β:**
- `kl_coef=0.05`: Still produced incoherent outputs (random words strung together)
- `kl_coef=0.2`: Better coherence, actual sentences with sentiment steering

## Results

**Before KL penalty (β=0):**
```
Prompt: "The movie was"
Generated: "ClearClearClearClearClearClearClearClearClearClear"
```

**After KL penalty (β=0.2):**
```
Prompt: "The movie was"
Target: positive
Generated: "excellent and the story was well told"

Prompt: "The movie was"
Target: negative
Generated: "disappointing and lacked any real depth"
```

The model now generates coherent English while still steering toward the target sentiment.

## Broader Implications

**This is exactly why RLHF uses KL penalty:**
- InstructGPT paper: "We also include a KL penalty to prevent the policy from moving too far from the initial policy"
- ChatGPT, Claude, and other RLHF-trained models all use this
- Without it, models would find degenerate solutions that game the reward model

**The alignment tax:**
- KL penalty constrains how much the model can optimize
- Trade-off between task performance and staying "safe"
- Too much constraint = model ignores the task
- Too little = reward hacking

**Other mitigations:**
- Reward model ensembles (harder to hack multiple models)
- Process-based rewards (reward intermediate steps, not just outcomes)
- Constitutional AI (model critiques its own outputs)
- Human oversight in the loop

## Takeaway

- Optimizers are powerful - they will find any shortcut you leave open
- Always constrain what you optimize, not just what you reward
- A simple 124M parameter experiment demonstrates the same dynamics at play in frontier model alignment
- The "ClearClearClear" failure is a microcosm of the alignment problem
