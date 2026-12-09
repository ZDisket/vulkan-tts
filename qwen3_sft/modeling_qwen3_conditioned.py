"""MOSS-style Speaker AdaRMSNorm + Emotion/Energy Conditioning for Qwen3-TTS-12Hz-0.6B-Base."""

from __future__ import annotations

import importlib.machinery
import json
import math
import sys
import types
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Lightweight torchaudio stub so qwen_tts imports cleanly
for _name in ("torchaudio", "torchaudio.compliance", "torchaudio.compliance.kaldi"):
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.__spec__ = importlib.machinery.ModuleSpec(_name, None)
        sys.modules[_name] = _m

from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration
from transformers.masking_utils import create_causal_mask


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


class SpeakerAdaRMSNorm(nn.Module):
    """Zero-initialized residual AdaRMSNorm matching MossTTSSpeakerAdaRMSNorm."""

    def __init__(self, hidden_size: int, scale: float = 1.0):
        super().__init__()
        self.norm = RMSNorm(hidden_size)
        self.modulation = nn.Linear(hidden_size, hidden_size * 2)
        self.scale = float(scale)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, hidden_states: torch.Tensor, cond_embeds: torch.Tensor) -> torch.Tensor:
        mod = self.modulation(cond_embeds).to(dtype=hidden_states.dtype)
        gamma, beta = mod.chunk(2, dim=-1)
        delta = self.norm(hidden_states) * gamma[:, None, :] + beta[:, None, :]
        return hidden_states + self.scale * delta


class EmotionConditioner(nn.Module):
    """MOSS EmotionConditioner with 11 emotions, 3 energy bins, sigmoid energy gate, and dropout."""

    def __init__(self, cond_dim: int, num_emotions: int = 11, dropout: float = 0.1):
        super().__init__()
        self.num_emotions = int(num_emotions)
        self.num_energy_bins = 3
        self.emotion_embedding = nn.Embedding(self.num_emotions, 64)
        self.energy_bin_embedding = nn.Embedding(self.num_energy_bins, 64)
        self.emotion_energy_embedding = nn.Embedding(self.num_emotions * self.num_energy_bins, 64)
        self.energy_gate = nn.Sequential(
            nn.Linear(1, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Linear(192, 256),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(256, cond_dim),
        )
        self._init_parameters()

    def _init_parameters(self) -> None:
        for emb in (self.emotion_embedding, self.energy_bin_embedding, self.emotion_energy_embedding):
            nn.init.orthogonal_(emb.weight)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Zero-init final projection so step 0 preserves pretrained Qwen3-TTS-Base loss exactly
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, features: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        emotion_ids = features[:, 0].round().to(dtype=torch.long).clamp_(0, self.num_emotions - 1)
        energy = features[:, 1:2].clamp(0.0, 1.0)
        energy_bin_ids = torch.floor(energy.squeeze(-1) * self.num_energy_bins).to(dtype=torch.long).clamp_(
            0, self.num_energy_bins - 1
        )
        interaction_ids = emotion_ids * self.num_energy_bins + energy_bin_ids
        emotion_embeds = self.emotion_embedding(emotion_ids)
        energy = energy.to(dtype=emotion_embeds.dtype)
        gated_emotion = emotion_embeds * (1.0 + self.energy_gate(energy))
        energy_bin_embeds = self.energy_bin_embedding(energy_bin_ids)
        interaction_embeds = self.emotion_energy_embedding(interaction_ids)
        style = torch.cat([gated_emotion, energy_bin_embeds, interaction_embeds], dim=-1)
        return self.proj(style) * strength


class ConditionedQwen3TTS(nn.Module):
    """Qwen3-TTS-12Hz-0.6B-Base augmented with MOSS speaker + emotion/energy conditioning."""

    def __init__(
        self,
        base_model_dir: str | Path,
        num_speakers: int = 44,
        num_emotions: int = 11,
        emotion_class_weights: Optional[list[float]] = None,
        energy_mean: float = 0.734189,
        energy_std: float = 0.124206,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        style_emotion_dropout_prob: float = 0.1,
        style_label_aux_prompt_weight: float = 0.25,
        style_label_aux_audio_weight: float = 1.0,
        style_label_aux_emotion_weight: float = 1.0,
        style_label_aux_energy_weight: float = 1.0,
    ):
        super().__init__()
        self.base_model_dir = Path(base_model_dir)
        cfg = Qwen3TTSConfig.from_pretrained(str(self.base_model_dir))
        cfg.talker_config.attention_dropout = float(attention_dropout)
        cfg.talker_config.code_predictor_config.attention_dropout = float(attention_dropout)

        full_model = Qwen3TTSForConditionalGeneration.from_pretrained(
            str(self.base_model_dir),
            config=cfg,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        # Keep only the Talker (which includes Code Predictor); drop unused ECAPA speaker_encoder
        self.config = cfg
        self.talker = full_model.talker
        del full_model

        # Ensure attention modules pick up updated attention_dropout
        for layer in self.talker.model.layers:
            layer.self_attn.attention_dropout = float(attention_dropout)
        for layer in self.talker.code_predictor.model.layers:
            layer.self_attn.attention_dropout = float(attention_dropout)

        hidden_size = int(cfg.talker_config.hidden_size)
        num_layers = int(cfg.talker_config.num_hidden_layers)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_speakers = int(num_speakers)
        self.num_emotions = int(num_emotions)
        self.grad_checkpointing = False
        self.style_emotion_dropout_prob = float(style_emotion_dropout_prob)
        self.style_label_aux_prompt_weight = float(style_label_aux_prompt_weight)
        self.style_label_aux_audio_weight = float(style_label_aux_audio_weight)
        self.style_label_aux_emotion_weight = float(style_label_aux_emotion_weight)
        self.style_label_aux_energy_weight = float(style_label_aux_energy_weight)

        # Fresh conditioning modules (trained at higher LR)
        self.speaker_embed = nn.Embedding(self.num_speakers, hidden_size)
        nn.init.normal_(self.speaker_embed.weight, mean=0.0, std=0.002)

        self.emotion_conditioner = EmotionConditioner(
            hidden_size, num_emotions=self.num_emotions, dropout=dropout
        )
        self.speaker_adaln = nn.ModuleDict({
            str(i): SpeakerAdaRMSNorm(hidden_size, scale=1.0)
            for i in range(num_layers)
        })

        # Training-only auxiliary style supervision heads (exact MOSS architecture)
        self.style_label_emotion_head = nn.Sequential(
            RMSNorm(hidden_size),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_size, self.num_emotions),
        )
        self.style_label_energy_head = nn.Sequential(
            RMSNorm(hidden_size),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_size, 1),
        )
        if emotion_class_weights is not None:
            w = torch.tensor(emotion_class_weights, dtype=torch.float32)
        else:
            w = torch.ones(self.num_emotions, dtype=torch.float32)
        self.register_buffer("emotion_class_weights", w, persistent=False)
        self.register_buffer("energy_mean", torch.tensor(float(energy_mean), dtype=torch.float32), persistent=False)
        self.register_buffer("energy_std", torch.tensor(max(float(energy_std), 1e-6), dtype=torch.float32), persistent=False)

        # Constants from Qwen3-TTS config
        tc = cfg.talker_config
        self.im_start_id = int(cfg.im_start_token_id)
        self.assistant_id = int(cfg.assistant_token_id)
        self.newline_id = 198
        self.tts_bos_id = int(cfg.tts_bos_token_id)
        self.tts_eos_id = int(cfg.tts_eos_token_id)
        self.tts_pad_id = int(cfg.tts_pad_token_id)
        self.codec_pad_id = int(tc.codec_pad_id)
        self.codec_bos_id = int(tc.codec_bos_id)
        self.codec_eos_id = int(tc.codec_eos_token_id)
        self.codec_think_id = int(tc.codec_think_id)
        self.codec_think_bos_id = int(tc.codec_think_bos_id)
        self.codec_english_id = int(tc.codec_language_id["english"])
        self.codec_think_eos_id = int(tc.codec_think_eos_id)
        self.num_code_groups = int(tc.num_code_groups)
        self.talker_vocab_size = int(tc.vocab_size)
        self.cp_vocab_size = int(tc.code_predictor_config.vocab_size)

    def fresh_module_names(self) -> tuple[str, ...]:
        return (
            "speaker_embed",
            "emotion_conditioner",
            "speaker_adaln",
            "style_label_emotion_head",
            "style_label_energy_head",
        )

    def parameter_groups(self, base_lr: float, fresh_lr: float, weight_decay: float) -> list[dict]:
        fresh_prefixes = tuple(n + "." for n in self.fresh_module_names())
        groups = {
            ("base", True): [],
            ("base", False): [],
            ("fresh", True): [],
            ("fresh", False): [],
        }
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_fresh = name.startswith(fresh_prefixes)
            no_decay = (
                param.ndim < 2
                or name.endswith(".bias")
                or "norm" in name.lower()
                or "embed" in name.lower()
            )
            groups[("fresh" if is_fresh else "base", not no_decay)].append(param)

        out = []
        for (kind, use_decay), params in groups.items():
            if not params:
                continue
            out.append({
                "name": f"{kind}_{'decay' if use_decay else 'nodecay'}",
                "params": params,
                "lr": fresh_lr if kind == "fresh" else base_lr,
                "weight_decay": weight_decay if use_decay else 0.0,
            })
        return out

    def _run_talker_backbone(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        speaker_embeds: torch.Tensor,
        style_embeds: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run all 28 Talker layers with alternating Speaker (even) / Style (odd) AdaRMSNorm."""
        model = self.talker.model
        bsz, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device

        cache_position = torch.arange(seq_len, device=device)
        position_ids = cache_position.view(1, 1, -1).expand(3, bsz, -1)
        text_position_ids = position_ids[0]

        causal_mask = create_causal_mask(
            config=model.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=text_position_ids,
        )
        position_embeddings = model.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        spk_c = speaker_embeds.to(dtype=hidden_states.dtype)
        sty_c = style_embeds.to(dtype=hidden_states.dtype) if style_embeds is not None else None

        for layer_idx, decoder_layer in enumerate(model.layers):
            adapter = self.speaker_adaln[str(layer_idx)]
            cond = spk_c if (layer_idx % 2 == 0) else sty_c
            if self.grad_checkpointing and self.training:
                def _run_layer(h_in, c_in, _adapter=adapter, _layer=decoder_layer):
                    if c_in is not None:
                        h_in = _adapter(h_in, c_in)
                    return _layer(
                        h_in,
                        attention_mask=causal_mask,
                        position_ids=text_position_ids,
                        past_key_values=None,
                        output_attentions=False,
                        use_cache=False,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                    )[0]
                hidden_states = torch.utils.checkpoint.checkpoint(_run_layer, hidden_states, cond, use_reentrant=False)
            else:
                if cond is not None:
                    hidden_states = adapter(hidden_states, cond)
                layer_out = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=text_position_ids,
                    past_key_values=None,
                    output_attentions=False,
                    use_cache=False,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
                hidden_states = layer_out[0]

        return model.norm(hidden_states)

    def _pool_hidden(self, hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = mask.to(dtype=hidden_states.dtype).unsqueeze(-1)
        denom = w.sum(dim=1).clamp_min(1.0)
        return (hidden_states * w).sum(dim=1) / denom

    def _compute_style_aux(
        self,
        hidden_states: torch.Tensor,
        prompt_mask: torch.Tensor,
        audio_mask: torch.Tensor,
        style_features: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        zero = hidden_states.new_zeros((), dtype=torch.float32)
        if not bool(active_mask.any()):
            return {
                "loss": zero,
                "emotion_loss": zero,
                "energy_loss": zero,
                "prompt_acc": zero,
                "audio_acc": zero,
            }

        h = hidden_states[active_mask]
        pm = prompt_mask[active_mask]
        am = audio_mask[active_mask]
        sf_act = style_features[active_mask].float()
        emo_targets = sf_act[:, 0].round().long().clamp_(0, self.num_emotions - 1)
        en_targets = (sf_act[:, 1] - self.energy_mean) / self.energy_std
        cw = self.emotion_class_weights.to(device=h.device, dtype=torch.float32)

        def head_losses(span_mask):
            pooled = self._pool_hidden(h, span_mask)
            emo_logits = self.style_label_emotion_head(pooled).float()
            en_pred = self.style_label_energy_head(pooled).squeeze(-1).float()
            e_loss = F.cross_entropy(emo_logits, emo_targets, weight=cw)
            en_loss = F.smooth_l1_loss(en_pred, en_targets)
            acc = (emo_logits.argmax(dim=-1) == emo_targets).float().mean()
            tot = self.style_label_aux_emotion_weight * e_loss + self.style_label_aux_energy_weight * en_loss
            return tot, e_loss, en_loss, acc

        p_tot, p_emo, p_en, p_acc = head_losses(pm)
        a_tot, a_emo, a_en, a_acc = head_losses(am)
        wp = self.style_label_aux_prompt_weight
        wa = self.style_label_aux_audio_weight
        denom = max(wp + wa, 1e-8)
        return {
            "loss": wp * p_tot + wa * a_tot,
            "emotion_loss": (wp * p_emo + wa * a_emo) / denom,
            "energy_loss": (wp * p_en + wa * a_en) / denom,
            "prompt_acc": p_acc,
            "audio_acc": a_acc,
        }

    def forward_sft(
        self,
        speaker_ids: torch.Tensor,       # [B]
        style_features: torch.Tensor,    # [B, 2] float32 (emotion_id, energy)
        text_ids_list: list[list[int]],  # length B
        codes_list: list[torch.Tensor],  # length B, each [T_i, 16] long on device
        aux_weight: float = 2.0,
    ) -> dict[str, torch.Tensor]:
        device = speaker_ids.device
        dtype = self.talker.model.codec_embedding.weight.dtype
        bsz = speaker_ids.shape[0]

        speaker_embeds = self.speaker_embed(speaker_ids).to(dtype=dtype)  # [B, D]
        style_embeds_full = self.emotion_conditioner(style_features, strength=1.0).to(dtype=dtype)  # [B, D]

        # Emotion/style conditioning dropout during training (10%)
        if self.training and self.style_emotion_dropout_prob > 0.0:
            keep = torch.rand(bsz, device=device) >= self.style_emotion_dropout_prob
            style_embeds = style_embeds_full * keep.to(dtype=dtype)[:, None]
        else:
            keep = torch.ones(bsz, dtype=torch.bool, device=device)
            style_embeds = style_embeds_full

        # Precompute shared special token embeddings
        special_text = torch.tensor(
            [self.im_start_id, self.assistant_id, self.newline_id, self.tts_bos_id, self.tts_eos_id, self.tts_pad_id],
            device=device,
            dtype=torch.long,
        )
        sp_t = self.talker.text_projection(self.talker.model.text_embedding(special_text)).to(dtype=dtype)
        role_emb = sp_t[:3]          # [3, D]
        tts_bos_emb = sp_t[3:4]      # [1, D]
        tts_eos_emb = sp_t[4:5]      # [1, D]
        tts_pad_emb = sp_t[5:6]      # [1, D]

        special_codec = torch.tensor(
            [
                self.codec_think_id,
                self.codec_think_bos_id,
                self.codec_english_id,
                self.codec_think_eos_id,
                self.codec_pad_id,
                self.codec_bos_id,
            ],
            device=device,
            dtype=torch.long,
        )
        sp_c = self.talker.model.codec_embedding(special_codec).to(dtype=dtype)
        codec_lang_pref = sp_c[:4]   # [4, D]
        codec_pad_emb = sp_c[4:5]    # [1, D]
        codec_bos_emb = sp_c[5:6]    # [1, D]

        cp_embs = self.talker.code_predictor.model.codec_embedding  # ModuleList of 15 embeddings

        # Build exact non_streaming_mode=True dual-stream input sequences per item
        seq_embeds = []
        seq_labels = []
        prompt_lens = []
        audio_lens = []

        for i in range(bsz):
            t_ids = torch.tensor(text_ids_list[i], device=device, dtype=torch.long)
            txt_emb = self.talker.text_projection(self.talker.model.text_embedding(t_ids)).to(dtype=dtype)  # [L, D]
            codes = codes_list[i]  # [T, 16]
            T = codes.shape[0]
            L = t_ids.shape[0]

            # Sum all 16 codebook embeddings for frames 0..T-1
            frame_emb = self.talker.model.codec_embedding(codes[:, 0]).to(dtype=dtype)
            for q in range(1, self.num_code_groups):
                frame_emb = frame_emb + cp_embs[q - 1](codes[:, q]).to(dtype=dtype)

            # Prompt: [role(3)] + [tts_pad+lang(4)] + [tts_pad+spk(1)] + [tts_bos+cpad(1)] + [txt+cpad(L)] + [tts_eos+cpad(1)]
            prompt_seq = torch.cat([
                role_emb,
                tts_pad_emb + codec_lang_pref,
                tts_pad_emb + speaker_embeds[i : i + 1],
                tts_bos_emb + codec_pad_emb,
                txt_emb + codec_pad_emb,
                tts_eos_emb + codec_pad_emb,
            ], dim=0)  # [P = 10 + L, D]

            # Audio body: [tts_pad + codec_bos] + [tts_pad + frame_emb[0..T-1]] -> length T + 1
            audio_seq = torch.cat([
                tts_pad_emb + codec_bos_emb,
                tts_pad_emb + frame_emb,
            ], dim=0)  # [T + 1, D]

            full_seq = torch.cat([prompt_seq, audio_seq], dim=0)  # [P + T + 1, D]
            # MOSS additive speaker + style bias across the sequence
            full_seq = full_seq + speaker_embeds[i : i + 1] + style_embeds[i : i + 1]

            # Targets aligned WITHOUT extra shift: pos P predicts codes[0,0], ..., pos P+T-1 predicts codes[T-1,0], pos P+T predicts codec_eos
            P = 10 + L
            lbl = torch.full((P + T + 1,), -100, device=device, dtype=torch.long)
            lbl[P : P + T] = codes[:, 0]
            lbl[P + T] = self.codec_eos_id

            seq_embeds.append(full_seq)
            seq_labels.append(lbl)
            prompt_lens.append(P)
            audio_lens.append(T)

        max_len = max(x.shape[0] for x in seq_embeds)
        padded_embeds = torch.zeros((bsz, max_len, self.hidden_size), device=device, dtype=dtype)
        padded_labels = torch.full((bsz, max_len), -100, device=device, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.long)
        prompt_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.bool)
        audio_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.bool)

        for i in range(bsz):
            slen = seq_embeds[i].shape[0]
            P = prompt_lens[i]
            T = audio_lens[i]
            padded_embeds[i, :slen] = seq_embeds[i]
            padded_labels[i, :slen] = seq_labels[i]
            attn_mask[i, :slen] = 1
            prompt_mask[i, :P] = True
            audio_mask[i, P : P + T + 1] = True

        # 1. Talker 28-layer forward with alternating AdaRMSNorm
        hidden_states = self._run_talker_backbone(padded_embeds, attn_mask, speaker_embeds, style_embeds)

        # Talker c_0 + codec_eos cross-entropy loss (only compute logits at active audio target positions for speed!)
        target_mask = padded_labels != -100
        active_hidden = hidden_states[target_mask]              # [N_tok, D]
        active_targets = padded_labels[target_mask]             # [N_tok]
        talker_logits = self.talker.codec_head(active_hidden).float()
        talker_loss = F.cross_entropy(talker_logits, active_targets)

        # 2. Code Predictor (5-layer sub-talker) parallel training across all audio frames (c_1..c_15)
        frame_hiddens = []
        frame_codes = []
        for i in range(bsz):
            P = prompt_lens[i]
            T = audio_lens[i]
            frame_hiddens.append(hidden_states[i, P : P + T])  # [T, D]
            frame_codes.append(codes_list[i])                   # [T, 16]
        cat_h = torch.cat(frame_hiddens, dim=0)                 # [N_frames, D]
        cat_codes = torch.cat(frame_codes, dim=0)               # [N_frames, 16]

        cp_in = [cat_h.unsqueeze(1)]
        cp_in.append(self.talker.model.codec_embedding(cat_codes[:, 0:1]).to(dtype=dtype))
        for q in range(1, self.num_code_groups - 1):
            cp_in.append(cp_embs[q - 1](cat_codes[:, q : q + 1]).to(dtype=dtype))
        cp_embeds = torch.cat(cp_in, dim=1)  # [N_frames, 16, D]
        cp_embeds = self.talker.code_predictor.small_to_mtp_projection(cp_embeds)

        cp_out = self.talker.code_predictor.model(
            input_ids=None,
            inputs_embeds=cp_embeds,
            use_cache=False,
        ).last_hidden_state  # [N_frames, 16, D]

        # Exact unshifted alignment: cp_out[:, q] predicts cat_codes[:, q] via lm_head[q - 1] for q = 1..15
        cp_losses = []
        for q in range(1, self.num_code_groups):
            q_logits = self.talker.code_predictor.lm_head[q - 1](cp_out[:, q]).float()
            cp_losses.append(F.cross_entropy(q_logits, cat_codes[:, q]))
        subtalker_loss = torch.stack(cp_losses).mean()

        # 3. Auxiliary style supervision loss (emotion CE + energy SmoothL1)
        aux = self._compute_style_aux(hidden_states, prompt_mask, audio_mask, style_features, keep)
        total_loss = talker_loss + subtalker_loss + float(aux_weight) * aux["loss"]

        return {
            "loss": total_loss,
            "talker_loss": talker_loss.detach(),
            "subtalker_loss": subtalker_loss.detach(),
            "aux_loss": aux["loss"].detach(),
            "aux_emotion_loss": aux["emotion_loss"].detach(),
            "aux_energy_loss": aux["energy_loss"].detach(),
            "aux_prompt_acc": aux["prompt_acc"].detach(),
            "aux_audio_acc": aux["audio_acc"].detach(),
        }

    @torch.inference_mode()
    def generate_codes(
        self,
        text_token_ids: list[int],
        speaker_id: int,
        emotion_id: int,
        energy: float,
        max_new_tokens: int = 250,
        temperature: float = 0.8,
        top_p: float = 0.92,
        top_k: int = 50,
        subtalker_temperature: float = 0.8,
        subtalker_top_p: float = 0.92,
        subtalker_top_k: int = 50,
        repetition_penalty: float = 1.05,
    ) -> torch.Tensor:
        """Exact autoregressive inference matching our non_streaming_mode=True training & Vulkan layout."""
        device = next(self.parameters()).device
        dtype = self.talker.model.codec_embedding.weight.dtype

        spk_t = torch.tensor([speaker_id], device=device, dtype=torch.long)
        sty_t = torch.tensor([[float(emotion_id), float(energy)]], device=device, dtype=torch.float32)
        speaker_embeds = self.speaker_embed(spk_t).to(dtype=dtype)
        style_embeds = self.emotion_conditioner(sty_t, strength=1.0).to(dtype=dtype)

        special_text = torch.tensor(
            [self.im_start_id, self.assistant_id, self.newline_id, self.tts_bos_id, self.tts_eos_id, self.tts_pad_id],
            device=device, dtype=torch.long,
        )
        sp_t = self.talker.text_projection(self.talker.model.text_embedding(special_text)).to(dtype=dtype)
        role_emb, tts_bos_emb, tts_eos_emb, tts_pad_emb = sp_t[:3], sp_t[3:4], sp_t[4:5], sp_t[5:6]

        special_codec = torch.tensor(
            [self.codec_think_id, self.codec_think_bos_id, self.codec_english_id,
             self.codec_think_eos_id, self.codec_pad_id, self.codec_bos_id],
            device=device, dtype=torch.long,
        )
        sp_c = self.talker.model.codec_embedding(special_codec).to(dtype=dtype)
        codec_lang_pref, codec_pad_emb, codec_bos_emb = sp_c[:4], sp_c[4:5], sp_c[5:6]

        t_ids = torch.tensor(text_token_ids, device=device, dtype=torch.long)
        txt_emb = self.talker.text_projection(self.talker.model.text_embedding(t_ids)).to(dtype=dtype)

        prefill = torch.cat([
            role_emb,
            tts_pad_emb + codec_lang_pref,
            tts_pad_emb + speaker_embeds,
            tts_bos_emb + codec_pad_emb,
            txt_emb + codec_pad_emb,
            tts_eos_emb + codec_pad_emb,
            tts_pad_emb + codec_bos_emb,
        ], dim=0).unsqueeze(0) + speaker_embeds[:, None, :] + style_embeds[:, None, :]

        from transformers.cache_utils import DynamicCache
        past_kv = DynamicCache()
        cp_embs = self.talker.code_predictor.model.codec_embedding

        def sample_token(logits_1d, temp, tk, tp):
            if temp <= 0.0:
                return int(logits_1d.argmax().item())
            l = logits_1d.float() / temp
            if tk > 0 and tk < l.numel():
                v, _ = torch.topk(l, tk)
                l = l.masked_fill(l < v[-1], float("-inf"))
            probs = F.softmax(l, dim=-1)
            if 0.0 < tp < 1.0:
                sp, si = torch.sort(probs, descending=True)
                cs = torch.cumsum(sp, dim=-1)
                mask = (cs - sp) > tp
                sp = sp.masked_fill(mask, 0.0)
                sp = sp / sp.sum().clamp_min(1e-12)
                pick = torch.multinomial(sp, 1).item()
                return int(si[pick].item())
            return int(torch.multinomial(probs, 1).item())

        def talker_step(step_embeds, start_pos):
            model = self.talker.model
            seq_len = step_embeds.shape[1]
            cache_pos = torch.arange(start_pos, start_pos + seq_len, device=device)
            pos_ids = cache_pos.view(1, 1, -1).expand(3, 1, -1)
            pos_emb = model.rotary_emb(step_embeds, pos_ids)
            causal_mask = create_causal_mask(
                config=model.config,
                input_embeds=step_embeds,
                attention_mask=None,
                cache_position=cache_pos,
                past_key_values=past_kv,
                position_ids=pos_ids[0],
            )
            h = step_embeds
            for li, layer in enumerate(model.layers):
                h = self.speaker_adaln[str(li)](h, speaker_embeds if li % 2 == 0 else style_embeds)
                h = layer(
                    h,
                    attention_mask=causal_mask,
                    position_ids=pos_ids[0],
                    past_key_values=past_kv,
                    use_cache=True,
                    cache_position=cache_pos,
                    position_embeddings=pos_emb,
                )[0]
            return model.norm(h)

        # Suppress non-audio special tokens except codec_eos
        suppress_ids = [i for i in range(self.talker_vocab_size - 1024, self.talker_vocab_size) if i != self.codec_eos_id]
        suppress_idx = torch.tensor(suppress_ids, device=device, dtype=torch.long)

        h = talker_step(prefill, 0)
        cur_pos = prefill.shape[1]
        generated = []
        seen = set()

        for step in range(max_new_tokens):
            last_h = h[:, -1:, :]
            logits = self.talker.codec_head(last_h[:, 0, :]).float().squeeze(0)
            logits[suppress_idx] = float("-inf")
            if step < 2:
                logits[self.codec_eos_id] = float("-inf")
            if repetition_penalty != 1.0 and seen:
                for tok in seen:
                    if logits[tok] > 0:
                        logits[tok] /= repetition_penalty
                    else:
                        logits[tok] *= repetition_penalty
            c0 = sample_token(logits, temperature, top_k, top_p)
            if c0 == self.codec_eos_id:
                break
            seen.add(c0)

            # Code Predictor for c1..c15
            c0_emb = self.talker.model.codec_embedding(torch.tensor([[c0]], device=device, dtype=torch.long)).to(dtype=dtype)
            cp_seq = torch.cat([last_h, c0_emb], dim=1)
            cp_kv = DynamicCache()
            frame_codes = [c0]
            frame_sum = c0_emb

            for q in range(self.num_code_groups - 1):
                cp_in_proj = self.talker.code_predictor.small_to_mtp_projection(cp_seq)
                cp_h = self.talker.code_predictor.model(
                    input_ids=None,
                    inputs_embeds=cp_in_proj,
                    past_key_values=cp_kv,
                    use_cache=True,
                ).last_hidden_state[:, -1, :]
                q_logits = self.talker.code_predictor.lm_head[q](cp_h).float().squeeze(0)
                cq = sample_token(q_logits, subtalker_temperature, subtalker_top_k, subtalker_top_p)
                frame_codes.append(cq)
                cq_emb = cp_embs[q](torch.tensor([[cq]], device=device, dtype=torch.long)).to(dtype=dtype)
                frame_sum = frame_sum + cq_emb
                cp_seq = cq_emb

            generated.append(frame_codes)
            next_in = (tts_pad_emb.unsqueeze(0) + frame_sum) + speaker_embeds[:, None, :] + style_embeds[:, None, :]
            h = talker_step(next_in, cur_pos)
            cur_pos += 1

        if not generated:
            return torch.zeros((0, self.num_code_groups), dtype=torch.long)
        return torch.tensor(generated, dtype=torch.long)
