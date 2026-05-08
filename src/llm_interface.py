"""LLM interface for TinyLlama-1.1B-Chat ."""

import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.config import (
    LLM_MODEL_NAME, USE_4BIT, MAX_NEW_TOKENS, TEMPERATURE, setup_logging
)

setup_logging()
logger = logging.getLogger(__name__)


class LLMInterface:
    """Wrapper for TinyLlama inference (CPU/GPU compatible)."""

    def __init__(self,
                 model_name: str = LLM_MODEL_NAME,
                 use_4bit: bool = USE_4BIT,
                 device_map: str = "auto"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # TinyLlama is small enough; skip 4-bit on CPU for stability
        if use_4bit and self.device == "cuda":
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            bnb_config = None
            if use_4bit:
                logger.warning("4-bit quantization requested but CUDA unavailable. Using full precision.")
            else:
                logger.info("Loading model in full precision (CPU mode).")

        logger.info(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map if self.device == "cuda" else "cpu",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )

        # TinyLlama tokenizer often lacks pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("Model loaded successfully.")

    def generate(self, prompt: str,
                 max_new_tokens: int = MAX_NEW_TOKENS,
                 temperature: float = TEMPERATURE,
                 do_sample: bool = False) -> str:
        """Generate response using TinyLlama's chat template."""
        messages = [{"role": "user", "content": prompt}]

        # Use the model's built-in chat template
        try:
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        except (AttributeError, ValueError):
            # Fallback for models without a chat template
            formatted_prompt = f"<|user|>\n{prompt}\n<|assistant|>\n"

        inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )

        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        return response.strip()

    def create_rag_prompt(self, context: str, question: str) -> str:
        """Build a RAG prompt using TinyLlama's Zephyr chat template."""
        system_msg = "You are a helpful assistant that answers questions based ONLY on the provided context. If the answer cannot be found in the context, say \"I don't have enough information to answer that question.\""
        
        prompt = f"""<|system|>
{system_msg}</s>
<|user|>
Context:
{context}

Question: {question}</s>
<|assistant|>"""
        return prompt

    def __del__(self):
        """Clean up GPU memory if possible."""
        if hasattr(self, 'model') and self.device == "cuda":
            del self.model
            torch.cuda.empty_cache()