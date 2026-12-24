#!/usr/bin/env python3
"""
LLM2CLIP Llama-3-8B bidirectional text encoder.
Uses llm2vec.models.LlamaBiModel (bidirectional Llama-3 with is_causal=False)
and exact LLM2Vec prompt formatting & right-aligned mean pooling.
"""
import os
from typing import Dict, List, Sequence
import torch
import torch.nn as nn
from transformers import AutoTokenizer
from llm2vec.models import LlamaBiModel

DEFAULT_LLM_PATH = os.environ.get("LLM2CLIP_TEXT_ENCODER", "microsoft/LLM2CLIP-Llama-3-8B-Instruct-CC-Finetuned")


class LLM2CLIPTextEncoder(nn.Module):
    def __init__(
        self,
        model_path: str = DEFAULT_LLM_PATH,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = 512,
        doc_max_length: int = 512,
        skip_instruction: bool = True,
    ):
        super().__init__()
        self.max_length = max_length
        self.doc_max_length = doc_max_length
        self.skip_instruction = skip_instruction
        self.device_str = device

        local_only = os.path.isdir(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = LlamaBiModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            local_files_only=local_only,
            attn_implementation="sdpa",
        )
        self.model.config.use_cache = False
        self.model.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
        self.model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _prepare_pair(self, text: str):
        text = str(text).strip()
        # Word-truncate only if extremely long (> doc_max_length tokens)
        if len(text) > self.doc_max_length * 3:
            tok_len = len(self.tokenizer.encode(text, add_special_tokens=False))
            while tok_len > self.doc_max_length:
                words = text.split()
                if len(words) <= 1:
                    break
                ratio = self.doc_max_length / max(tok_len, 1)
                text = " ".join(words[: max(1, int(len(words) * ratio))])
                tok_len = len(self.tokenizer.encode(text, add_special_tokens=False))
        full_text = "<|start_header_id|>user<|end_header_id|>\n\n" + text + "<|eot_id|>"
        embed_text = text + "<|eot_id|>"
        return full_text, embed_text

    def tokenize(self, texts: Sequence[str]) -> Dict[str, torch.Tensor]:
        full_texts: List[str] = []
        embed_texts: List[str] = []
        for t in texts:
            ft, et = self._prepare_pair(t)
            full_texts.append(ft)
            embed_texts.append(et)

        features = self.tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        embed_lens = []
        for row_idx, et in enumerate(embed_texts):
            eids = self.tokenizer.encode(et, add_special_tokens=False, truncation=True, max_length=self.max_length)
            seq_len = int(features["attention_mask"][row_idx].sum().item())
            embed_lens.append(min(len(eids), seq_len) if self.skip_instruction else seq_len)
        features["embed_lens"] = torch.tensor(embed_lens, dtype=torch.long)
        return features

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 128, sort_by_length: bool = True) -> torch.Tensor:
        """Return [N, 4096] float32 CPU tensor in original order."""
        n = len(texts)
        if n == 0:
            return torch.empty((0, 4096), dtype=torch.float32)

        if sort_by_length and n > batch_size:
            order = sorted(range(n), key=lambda i: len(str(texts[i])))
        else:
            order = list(range(n))

        device = next(self.model.parameters()).device
        out_cpu = torch.empty((n, 4096), dtype=torch.float32)

        for s in range(0, n, batch_size):
            idxs = order[s : s + batch_size]
            batch_texts = [texts[i] for i in idxs]
            feats = self.tokenize(batch_texts)
            input_ids = feats["input_ids"].to(device, non_blocking=True)
            attention_mask = feats["attention_mask"].to(device, non_blocking=True)
            embed_lens = feats["embed_lens"].tolist()

            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                use_cache=False,
            )
            hs = out.last_hidden_state.float()  # [B, L, 4096]
            pooled = torch.stack(
                [hs[b, -el:, :].mean(dim=0) if el > 0 else hs[b, -1, :] for b, el in enumerate(embed_lens)],
                dim=0,
            ).cpu()
            for b, orig_i in enumerate(idxs):
                out_cpu[orig_i] = pooled[b]

        return out_cpu
