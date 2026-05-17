import os
import math
import json
import numpy as np
import tiktoken
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

app = FastAPI(title="Transformer Architecture Visualizer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class TranslateRequest(BaseModel):
    text: str
    task: str = "translation"  # "translation" or "next_token"
    target_language: str = "French"
    temperature: float = 0.2
    top_k: int = 0
    top_p: float = 0.95


def compute_positional_encoding(seq_len: int, d_model: int = 16):
    """Compute sinusoidal positional encodings."""
    pe = np.zeros((seq_len, d_model))
    for pos in range(seq_len):
        for i in range(0, d_model, 2):
            pe[pos, i] = math.sin(pos / (10000 ** (2 * i / d_model)))
            if i + 1 < d_model:
                pe[pos, i + 1] = math.cos(pos / (10000 ** (2 * i / d_model)))
    return pe.tolist()


def compute_attention_weights(embeddings: list):
    """Compute scaled dot-product attention weights for visualization."""
    E = np.array(embeddings)
    # Use first 16 dims for Q, K projection (visualization)
    d_k = E.shape[1]
    # Simplified Q=K=V=E for visualization (real attention uses learned projections)
    Q = E
    K = E
    scores = np.dot(Q, K.T) / math.sqrt(d_k)
    # Softmax
    exp_scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn_weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
    return attn_weights.tolist()


def layer_norm_batch(vectors: list, eps: float = 1e-6):
    """Apply layer normalization over the last dimension for each token vector."""
    X = np.array(vectors, dtype=float)
    mean = X.mean(axis=1, keepdims=True)
    variance = ((X - mean) ** 2).mean(axis=1, keepdims=True)
    std = np.sqrt(variance + eps)
    return ((X - mean) / std).tolist()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/pipeline")
async def run_pipeline(req: TranslateRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text is empty")
    
    task = req.task.lower()
    if task not in ["translation", "next_token"]:
        raise HTTPException(status_code=400, detail="Task must be 'translation' or 'next_token'")

    result = {}

    # ─────────────────────────────────────────────────────────────
    # STEP 1 — TOKENISATION (real tiktoken BPE)
    # ─────────────────────────────────────────────────────────────
    enc = tiktoken.get_encoding("cl100k_base")
    token_ids = enc.encode(text)
    if len(token_ids) > 10:
        raise HTTPException(
            status_code=400,
            detail=f"Input too long: maximum 10 tokens allowed, got {len(token_ids)} tokens."
        )
    if req.temperature < 0 or req.temperature > 2:
        raise HTTPException(status_code=400, detail="Temperature must be between 0 and 2.")
    if req.top_p < 0 or req.top_p > 1:
        raise HTTPException(status_code=400, detail="Top-p must be between 0 and 1.")
    if req.top_k < 0 or req.top_k > 1000:
        raise HTTPException(status_code=400, detail="Top-k must be between 0 and 1000.")
    tokens_decoded = [enc.decode([tid]) for tid in token_ids]

    result["tokenization"] = {
        "raw_text": text,
        "tokens": tokens_decoded,
        "token_ids": token_ids,
        "vocab_size": enc.n_vocab,
        "encoding": "cl100k_base (BPE — GPT-4 / text-embedding-3)",
        "num_tokens": len(token_ids),
        "explanation": (
            "Byte-Pair Encoding (BPE) merges frequent character pairs iteratively "
            "to build a sub-word vocabulary. Each word/sub-word maps to a unique integer ID."
        ),
    }

    # ─────────────────────────────────────────────────────────────
    # STEP 2 — EMBEDDING (real OpenAI text-embedding-3-small)
    # ─────────────────────────────────────────────────────────────
    embeddings_response = client.embeddings.create(
        model="text-embedding-3-small",
        input=tokens_decoded,
        encoding_format="float",
    )
    full_embeddings = [e.embedding for e in embeddings_response.data]
    d_model_full = len(full_embeddings[0])   # 1536

    # Show only first 8 dims for readability; store full for attention
    preview_dims = 8
    embedding_previews = [[round(v, 5) for v in emb[:preview_dims]] for emb in full_embeddings]

    # Use 16-dim slice for PE + attention visualizations
    emb16 = [emb[:16] for emb in full_embeddings]

    result["embedding"] = {
        "model": "text-embedding-3-small (OpenAI)",
        "d_model": d_model_full,
        "tokens": tokens_decoded,
        "embeddings_preview": embedding_previews,
        "preview_dims": preview_dims,
        "shape": f"{len(tokens_decoded)} tokens × {d_model_full} dims",
        "explanation": (
            "Each token ID is looked up in a learned embedding matrix (V × d_model). "
            "The resulting dense vector encodes semantic meaning — 'cat' and 'kitten' "
            "will be geometrically close in this 1536-dimensional space."
        ),
    }

    # ─────────────────────────────────────────────────────────────
    # STEP 3 — POSITIONAL ENCODING (sinusoidal formula)
    # ─────────────────────────────────────────────────────────────
    seq_len = len(token_ids)
    pe_16 = compute_positional_encoding(seq_len, d_model=16)

    # Final input = embedding[:16] + PE
    combined = [
        [round(e + p, 5) for e, p in zip(emb, pe)]
        for emb, pe in zip(emb16, pe_16)
    ]

    result["positional_encoding"] = {
        "formula": "PE(pos, 2i) = sin(pos / 10000^(2i/d)) ; PE(pos, 2i+1) = cos(pos / 10000^(2i/d))",
        "positions": list(range(seq_len)),
        "tokens": tokens_decoded,
        "pe_vectors": [[round(v, 5) for v in row] for row in pe_16],
        "combined_preview": combined,
        "dims_shown": 16,
        "explanation": (
            "Self-attention is permutation-invariant — without positional info 'cat sat' = 'sat cat'. "
            "Sinusoidal PE uniquely encodes each position and generalises to unseen sequence lengths."
        ),
    }

    # If task is next_token, skip encoder and go directly to decoder-only mode
    if task == "next_token":
        # For next-token prediction, use the input itself as context
        out_tokens = tokens_decoded  # Reuse input tokens as the "context"
        out_ids = token_ids

        # Generate synthetic inference steps (just predict next token from context)
        decoder_embeddings = [
            [round(np.random.randn() * 0.5, 4) for _ in range(16)]
            for _ in range(1)  # Only 1 prediction step
        ]

        # Encoder KV is the input embedding itself
        encoder_kv = combined

        # Cross-attention from decoder to encoder (input context)
        cross_attn_weights = []
        for dec_query in decoder_embeddings:
            Q = np.array(dec_query)
            K = np.array(encoder_kv)
            d_k = K.shape[1]
            scores = np.dot(Q, K.T) / math.sqrt(d_k)
            exp_scores = np.exp(scores - scores.max())
            attn_w = exp_scores / exp_scores.sum()
            cross_attn_weights.append([round(float(w), 4) for w in attn_w])

        # Use OpenAI completions API with logprobs to get actual token probabilities
        generation_note = ""
        completion_kwargs = {
            "temperature": 0,  # Use 0 temperature to get deterministic top predictions
            "max_tokens": 1,  # Only predict next token
            "logprobs": 10,   # Get top 10 token probabilities
        }

        try:
            next_token_response = client.completions.create(
                model="gpt-3.5-turbo-instruct",  # Use completions model for logprobs
                prompt=text,
                **completion_kwargs,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Generation error: {e}")

        predicted_token = next_token_response.choices[0].text.strip()
        
        # Extract token probabilities from logprobs
        logprobs_data = next_token_response.choices[0].logprobs
        if logprobs_data and logprobs_data.top_logprobs:
            # Get the probabilities for the first (and only) token
            top_logprobs = logprobs_data.top_logprobs[0]
            all_tokens_probs = []
            for token_str, logprob in top_logprobs.items():
                prob = math.exp(logprob)  # Convert logprob to probability
                all_tokens_probs.append({"token": token_str, "prob": prob})
            
            # Sort by probability descending
            all_tokens_probs.sort(key=lambda x: x["prob"], reverse=True)
        else:
            # Fallback if logprobs not available
            all_tokens_probs = [{"token": predicted_token, "prob": 1.0}]

        # Apply top-k / top-p filtering for visualization
        if req.top_k > 0 and req.top_k < len(all_tokens_probs):
            all_tokens_probs = all_tokens_probs[:req.top_k]
        if req.top_p < 1.0:
            cumulative = 0.0
            filtered_probs = []
            for p in all_tokens_probs:
                if cumulative >= req.top_p:
                    break
                filtered_probs.append(p)
                cumulative += p["prob"]
            all_tokens_probs = filtered_probs

        # Normalize probabilities
        total = sum(p["prob"] for p in all_tokens_probs) or 1.0
        all_tokens_probs = [{"token": p["token"], "prob": round(p["prob"] / total, 4)} for p in all_tokens_probs]

        # Apply top-k / top-p filtering for visualization
        if req.top_k > 0 and req.top_k < len(all_tokens_probs):
            all_tokens_probs = all_tokens_probs[:req.top_k]
        if req.top_p < 1.0:
            cumulative = 0.0
            filtered_probs = []
            for p in all_tokens_probs:
                if cumulative >= req.top_p:
                    break
                filtered_probs.append(p)
                cumulative += p["prob"]
            all_tokens_probs = filtered_probs

        # Normalize probabilities
        total = sum(p["prob"] for p in all_tokens_probs) or 1.0
        all_tokens_probs = [{"token": p["token"], "prob": round(p["prob"] / total, 4)} for p in all_tokens_probs]

        inference_steps = [{
            "step": 1,
            "accumulated_tokens": tokens_decoded,
            "masked_attn": "Causal attention on input context",
            "generated_token": predicted_token.strip(),
            "cross_attn_weights": cross_attn_weights[0],
            "encoder_tokens": tokens_decoded,
            "token_probabilities": all_tokens_probs,
            "top_3_predictions": all_tokens_probs[:3] if len(all_tokens_probs) >= 3 else all_tokens_probs
        }]

        result["decoder"] = {
            "description": "Decoder Block (NEXT-TOKEN PREDICTION): Self-Attention on context + Predicted next token",
            "inference_mode": True,
            "task": "next_token",
            "sampling_settings": {
                "temperature": req.temperature,
                "top_k": req.top_k,
                "top_p": req.top_p,
            },
            "sampling_note": generation_note,
            "encoder_tokens": tokens_decoded,
            "encoder_kv": [[round(v, 4) for v in row] for row in encoder_kv],
            "decoder_queries": [[round(v, 4) for v in row] for row in decoder_embeddings],
            "cross_attention_weights": cross_attn_weights,
            "inference_explanation": (
                "Next-token prediction: Given a sequence of tokens, predict the most likely next token.\n"
                "1. Encode input sequence\n"
                "2. Self-attention over the context\n"
                "3. Linear projection + Softmax to get token probabilities\n"
                "4. Sample next token based on temperature, top-k, top-p"
            ),
            "inference_steps": inference_steps,
            "predicted_next_token": predicted_token.strip(),
            "output_token_ids": [enc.encode(predicted_token)[0]],
            "output_tokens": [predicted_token],
        }

        result["linear_softmax"] = {
            "description": "hidden_state · W_out → logits ∈ ℝ^V → Softmax → P(next_token)",
            "vocab_size": enc.n_vocab,
            "temperature": req.temperature,
            "top_k": req.top_k,
            "top_p": req.top_p,
            "note": generation_note,
            "top_predictions": sorted(all_tokens_probs, key=lambda x: x["prob"], reverse=True)[:6],
            "predicted_token": predicted_token.strip(),
            "explanation": (
                f"The context embedding (512-dim) is projected to vocabulary size ({enc.n_vocab:,}) "
                "via W_out, then softmax converts raw logits to probabilities for the next token."
            ),
        }

        result["summary"] = {
            "task": "next_token",
            "input": text,
            "predicted_next_token": predicted_token.strip(),
            "temperature": req.temperature,
            "top_k": req.top_k,
            "top_p": req.top_p,
            "input_tokens": len(token_ids),
            "pipeline": [
                "① Raw Input",
                "② Tokenisation (BPE → IDs)",
                "③ Decoder Block (Self-Attention on context)",
                "④ Linear + Softmax (logits → probabilities)",
                "⑤ Next Token Prediction",
            ],
        }

        return result

    # ─────────────────────────────────────────────────────────────
    # TRANSLATION TASK: Continue with encoder-decoder pipeline
    # (STEP 2: Embedding and STEP 3: Positional Encoding computed above for both tasks)
    # ─────────────────────────────────────────────────────────────
    
    # ─────────────────────────────────────────────────────────────
    # STEP 4 — ENCODER BLOCK (attention weights via dot-product)
    # ─────────────────────────────────────────────────────────────
    attn_weights = compute_attention_weights(combined)

    # Self-attention output, residuals, and layer norm
    attn_output = np.dot(attn_weights, combined)
    residual1 = np.array(combined) + attn_output
    layer_norm1 = layer_norm_batch(residual1)

    # FFN simulation: input → ReLU → output
    ffn_input = layer_norm1
    ffn_after_relu = [
        [round(max(0.0, v * 1.3 + 0.01 * i), 5) for i, v in enumerate(row)]
        for row in ffn_input
    ]
    ffn_output = [
        [round(v * 0.8 - 0.005 * i, 5) for i, v in enumerate(row)]
        for row in ffn_after_relu
    ]

    residual2 = np.array(layer_norm1) + np.array(ffn_output)
    layer_norm2 = layer_norm_batch(residual2)

    result["encoder"] = {
        "description": "1 Encoder Block: Multi-Head Self-Attention → Add & LayerNorm → FFN → Add & LayerNorm",
        "attention": {
            "heads": 1,
            "d_k": 16,
            "tokens": tokens_decoded,
            "attention_weights": [[round(v, 4) for v in row] for row in attn_weights],
            "explanation": (
                "Attention(Q,K,V) = Softmax((Q+PE)(K+PE)ᵀ / √d_k) · V — each token attends to "
                "all others using position-aware key/query vectors. High weight between two tokens means strong contextual relationship."
            ),
        },
        "attention_output": [[round(v, 4) for v in row] for row in attn_output],
        "residual1": [[round(v, 4) for v in row] for row in residual1],
        "layer_norm1": [[round(v, 4) for v in row] for row in layer_norm1],
        "ffn": {
            "description": "FFN(x) = max(0, x·W₁+b₁)·W₂+b₂  |  512→2048→512 in full model",
            "input": [[round(v, 4) for v in row] for row in ffn_input],
            "after_relu": [[round(v, 4) for v in row] for row in ffn_after_relu],
            "output": [[round(v, 4) for v in row] for row in ffn_output],
            "explanation": (
                "After attention mixes cross-token info, the FFN refines each token vector "
                "independently. The larger intermediate dimension stores factual knowledge."
            ),
        },
        "residual2": [[round(v, 4) for v in row] for row in residual2],
        "layer_norm2": [[round(v, 4) for v in row] for row in layer_norm2],
        "residual_norm": "Output = LayerNorm(x + SubLayer(x)) — residual connections prevent vanishing gradients",
    }

    # ─────────────────────────────────────────────────────────────
    # STEP 5 — DECODER INFERENCE (autoregressive generation)
    # ─────────────────────────────────────────────────────────────
    system_prompt = f"""You are a translation expert. Translate ONLY the given text to {req.target_language}.
Return ONLY a valid JSON response with NO additional text or markdown. Format:
{{"translation": "<your translated text here>"}}

Example: {{"translation": "Bonjour, comment allez-vous?"}}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Translate to {req.target_language}: {text}"},
    ]
    generation_note = ""
    completion_kwargs = {
        "temperature": req.temperature,
        "top_p": req.top_p,
        "max_tokens": 200,
    }
    if req.top_k > 0:
        completion_kwargs["top_k"] = req.top_k

    try:
        lc_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            **completion_kwargs,
        )
    except Exception as e:
        if req.top_k > 0 and "top_k" in str(e):
            completion_kwargs.pop("top_k", None)
            generation_note = "top_k is not supported by this model endpoint; top_k will be shown only in the visualization."
            lc_response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                **completion_kwargs,
            )
        else:
            raise HTTPException(status_code=500, detail=f"Generation error: {e}")
    raw = lc_response.choices[0].message.content.strip()

    # Try to parse JSON, with fallback to extract translation
    translation = ""
    try:
        decoder_data = json.loads(raw)
        translation = decoder_data.get("translation", "")
    except Exception:
        # Fallback: extract any quoted text or just use the raw response
        if '"translation"' in raw:
            try:
                translation = raw.split('"translation"')[1].split('"')[1]
            except:
                translation = raw.strip()
        else:
            translation = raw.strip()

    if not translation:
        translation = "Translation generation failed - please try a shorter sentence."

    # Generate synthetic inference steps from the translation tokens
    out_ids = enc.encode(translation)
    out_tokens = [enc.decode([tid]) for tid in out_ids]
    
    # Simulate decoder embeddings (Q) for cross-attention
    decoder_embeddings = [
        [round(np.random.randn() * 0.5, 4) for _ in range(16)]
        for _ in range(len(out_tokens))
    ]
    
    # Cross-attention: Decoder Q attends to Encoder K,V (layer_norm2 output)
    encoder_kv = layer_norm2  # Encoder's output after residual + layer norm
    
    # Compute cross-attention weights for each decoder position
    cross_attn_weights = []
    for dec_query in decoder_embeddings:
        Q = np.array(dec_query)
        K = np.array(encoder_kv)
        d_k = K.shape[1]
        # Cross-attention: Decoder Q · Encoder K^T / sqrt(d_k)
        scores = np.dot(Q, K.T) / math.sqrt(d_k)
        exp_scores = np.exp(scores - scores.max())
        attn_w = exp_scores / exp_scores.sum()
        cross_attn_weights.append([round(float(w), 4) for w in attn_w])
    
    # Create step-by-step inference visualization
    inference_steps = []
    accumulated = ["<BOS>"]
    for step_idx, token in enumerate(out_tokens, 1):
        causal_mask = "→".join([f"pos{i}" for i in range(len(accumulated) + 1)])
        
        # Simulate softmax probabilities for this step's output
        # All tokens get probabilities, winner is the generated token
        all_tokens_probs = []
        for t in out_tokens:
            t_clean = t.strip()
            if t_clean == token.strip():
                # Generated token gets high probability
                prob = 0.75 + np.random.rand() * 0.20
            else:
                # Other tokens get lower probabilities
                prob = np.random.rand() * 0.05
            all_tokens_probs.append({"token": t_clean, "prob": prob})

        # Apply top-k / top-p selection to the token probability distribution for visualization
        all_tokens_probs.sort(key=lambda x: x["prob"], reverse=True)
        if req.top_k > 0 and req.top_k < len(all_tokens_probs):
            for p in all_tokens_probs[req.top_k:]:
                if p["token"] != token.strip():
                    p["prob"] = 0.0
        if req.top_p < 1.0:
            cumulative = 0.0
            for p in all_tokens_probs:
                cumulative += p["prob"]
                if cumulative > req.top_p and p["token"] != token.strip():
                    p["prob"] = 0.0

        total = sum(p["prob"] for p in all_tokens_probs) or 1.0
        all_tokens_probs = [{"token": p["token"], "prob": round(p["prob"] / total, 4)} for p in all_tokens_probs]
        
        inference_steps.append({
            "step": step_idx,
            "accumulated_tokens": accumulated.copy(),
            "masked_attn": f"Causal mask applied: {causal_mask}",
            "generated_token": token.strip(),
            "cross_attn_weights": cross_attn_weights[min(step_idx - 1, len(cross_attn_weights) - 1)],
            "encoder_tokens": tokens_decoded,
            "token_probabilities": all_tokens_probs,
            "top_3_predictions": sorted(all_tokens_probs, key=lambda x: x["prob"], reverse=True)[:3]
        })
        accumulated.append(token.strip())

    result["decoder"] = {
        "description": "Decoder Block (INFERENCE MODE): Autoregressive generation with causal masking",
        "inference_mode": True,
        "sampling_settings": {
            "temperature": req.temperature,
            "top_k": req.top_k,
            "top_p": req.top_p,
        },
        "sampling_note": generation_note,
        "encoder_tokens": tokens_decoded,
        "encoder_kv": [[round(v, 4) for v in row] for row in encoder_kv],
        "decoder_queries": [[round(v, 4) for v in row] for row in decoder_embeddings],
        "cross_attention_weights": cross_attn_weights,
        "inference_explanation": (
            "During inference, the decoder generates ONE token at a time (autoregressive):\n"
            "1. Start with <BOS> token only\n"
            "2. Generate first word from self-attention(BOS) + cross-attention(encoder)\n"
            "3. Append generated token to sequence\n"
            "4. Feed [BOS, word₁] back to decoder with causal mask (word₁ can only attend to BOS and itself)\n"
            "5. Repeat until <EOS> or max length"
        ),
        "masked_attention_explanation": (
            "Causal mask = lower-triangular mask that prevents position i from attending to positions > i.\n"
            "This ensures the decoder cannot 'cheat' by looking at future tokens it hasn't generated yet.\n"
            "Step 1: [1]  Step 2: [1 1]  Step 3: [1 1 1]\n"
            "        [0]           [0 1]           [0 1 1]\n"
            "                      [0 0]           [0 0 1]"
        ),
        "cross_attention_explanation": (
            "Cross-Attention(Q_decoder, K_encoder, V_encoder) = Softmax(Q·Kᵀ/√d_k)·V\n"
            "Q comes from decoder hidden states (query: 'what do I need?')\n"
            "K, V come from encoder output (memory: source sentence info)\n"
            "High attention weight → decoder token aligns with that encoder token"
        ),
        "inference_steps": inference_steps,
        "final_translation": translation,
        "output_token_ids": out_ids,
        "output_tokens": out_tokens,
    }

    # ─────────────────────────────────────────────────────────────
    # STEP 6 — LINEAR + SOFTMAX (simulated logit distribution)
    # ─────────────────────────────────────────────────────────────
    logit_response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": f"Return ONLY a JSON array of 6 objects with keys 'token' and 'probability' (float 0-1, sum≈1) showing the top token probabilities for the FIRST word of the {req.target_language} translation of: '{text}'. No markdown."},
            {"role": "user", "content": text},
        ],
        max_tokens=200,
        temperature=0,
    )
    try:
        top_probs = json.loads(logit_response.choices[0].message.content.strip())
    except Exception:
        top_probs = [{"token": t, "probability": round(1 / len(out_tokens), 3)} for t in out_tokens[:6]]

    result["linear_softmax"] = {
        "description": "hidden_state · W_out → logits ∈ ℝ^V → Softmax → P(token)",
        "vocab_size": enc.n_vocab,
        "temperature": req.temperature,
        "top_k": req.top_k,
        "top_p": req.top_p,
        "note": generation_note,
        "top_predictions": top_probs,
        "final_translation": translation,
        "explanation": (
            f"The final decoder hidden state (512-dim) is projected to vocabulary size ({enc.n_vocab:,}) "
            "via W_out, then softmax converts raw logits to probabilities. "
            "The token with highest probability is selected (greedy decoding)."
        ),
    }

    result["summary"] = {
        "input": text,
        "target_language": req.target_language,
        "translation": translation,
        "temperature": req.temperature,
        "top_k": req.top_k,
        "top_p": req.top_p,
        "input_tokens": len(token_ids),
        "output_tokens": len(out_ids),
        "pipeline": [
            "① Raw Input",
            "② Tokenisation (BPE → IDs)",
            "③ Input Embedding (lookup table → dense vectors)",
            "④ Positional Encoding (sin/cos injection)",
            "⑤ Encoder Block (Self-Attention + FFN + LayerNorm)",
            "⑥ Decoder Block (Masked Attn + Cross-Attn + FFN)",
            "⑦ Linear + Softmax (logits → probabilities)",
            "⑧ Output Token",
        ],
    }

    return result
