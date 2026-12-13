"""Unit tests for src/mmrlpp_runner.py including exact frozen-prefix equivalence."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.mmrlpp_runner import (
    EnsureRGB,
    MMRLppHyperParams,
    build_mmrlpp_cfg,
    clear_inference_cache,
    compute_cosine_lr_with_warmup,
    extract_trainable_state_dict,
    freeze_non_mmrlpp_parameters,
    infer_many_specialists_shared_prefix,
    load_inference_bundle_from_checkpoint,
    load_trainable_state_dict,
    prepare_inference_bundle,
    resolve_mmrlpp_hparams,
    run_text_prefix,
    run_text_suffix_mmrlpp,
    run_visual_prefix,
    run_visual_suffix_clip,
    run_visual_suffix_mmrlpp,
    train_mmrlpp_specialist,
)


# ---------------------------------------------------------------------------
# Faithful miniature replica of yunncheng/MMRL model_mmrlpp.py & trainers/mmrlpp.py
# ---------------------------------------------------------------------------


class _MiniResBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, *, text_layer: bool, rep_layers: list[int], n_rep: int, model: str, beta: float, idx: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.ln_2 = nn.LayerNorm(d_model)
        self.layer = idx + 1
        self.rep_tokens_layers = list(rep_layers)
        self.text_layer = text_layer
        self.n_rep_tokens = n_rep
        self.model = model
        self.beta = beta
        self.attn_mask = None

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        if self.text_layer:
            l = x.shape[0]
            mask = torch.full((l, l), float("-inf"), device=x.device, dtype=x.dtype).triu_(1)
        else:
            mask = None
        return self.attn(x, x, x, need_weights=False, attn_mask=mask)[0]

    def forward(self, inputs):
        if self.model == "CLIP":
            x = inputs
            x = x + self._attention(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x

        x, compound_rep_tokens, counter = inputs[0], inputs[1], inputs[2]
        beta = self.beta
        if len(compound_rep_tokens) > 0 and self.layer in self.rep_tokens_layers:
            ctx = compound_rep_tokens[counter].expand(x.shape[1], -1, -1).permute(1, 0, 2)
            if self.layer == self.rep_tokens_layers[0]:
                x = torch.cat([x[:1], ctx, x[1:]], dim=0)
            else:
                pre = x[1 : 1 + self.n_rep_tokens]
                x = torch.cat([x[:1], beta * ctx + (1.0 - beta) * pre, x[1 + self.n_rep_tokens :]], dim=0)
            counter += 1
        x = x + self._attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return [x, compound_rep_tokens, counter]


class _MiniTransformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, *, text_layer: bool, rep_layers: list[int], n_rep: int, model: str, beta: float):
        super().__init__()
        self.resblocks = nn.Sequential(
            *[
                _MiniResBlock(width, heads, text_layer=text_layer, rep_layers=rep_layers, n_rep=n_rep, model=model, beta=beta, idx=i)
                for i in range(layers)
            ]
        )

    def forward(self, x):
        return self.resblocks(x)


class _MiniVisual(nn.Module):
    def __init__(self, *, width: int = 32, output_dim: int = 16, layers: int = 4, rep_layers=(3, 4), n_rep: int = 3, lora_dim: int = 4, model: str = "MMRLpp", beta: float = 0.7):
        super().__init__()
        self.input_resolution = 16
        self.conv1 = nn.Conv2d(3, width, kernel_size=8, stride=8, bias=False)
        self.class_embedding = nn.Parameter(torch.randn(width) * 0.02)
        self.positional_embedding = nn.Parameter(torch.randn(5, width) * 0.02)
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = _MiniTransformer(width, layers, 4, text_layer=False, rep_layers=list(rep_layers), n_rep=n_rep, model=model, beta=beta)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.randn(width, output_dim) * 0.05)
        self.A = nn.Parameter(torch.randn(width, lora_dim) * 0.05)
        self.B = nn.Parameter(torch.zeros(lora_dim, output_dim))
        self.model = model

    def forward(self, inputs):
        if self.model == "CLIP":
            x = inputs
        else:
            x, rep_tokens = inputs[0], inputs[1]
        x = self.conv1(x).reshape(x.shape[0], self.conv1.out_channels, -1).permute(0, 2, 1)
        cls_tok = self.class_embedding + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls_tok, x], dim=1) + self.positional_embedding
        x = self.ln_pre(x).permute(1, 0, 2)
        if self.model == "CLIP":
            x = self.transformer(x).permute(1, 0, 2)
            return self.ln_post(x[:, 0, :]) @ self.proj
        x = self.transformer([x, rep_tokens, 0])[0].permute(1, 0, 2)
        n_t = rep_tokens[0].shape[0]
        x_rep = self.ln_post(x[:, 1 : 1 + n_t, :]).mean(dim=1) @ (self.proj + self.A @ self.B)
        x_cls = self.ln_post(x[:, 0, :]) @ self.proj
        return x_cls, x_rep


class _MiniCLIP(nn.Module):
    def __init__(self, *, model: str = "MMRLpp", rep_layers=(3, 4), n_rep: int = 3, beta: float = 0.7):
        super().__init__()
        self.visual = _MiniVisual(model=model, rep_layers=rep_layers, n_rep=n_rep, beta=beta)
        self.transformer = _MiniTransformer(24, 4, 4, text_layer=True, rep_layers=list(rep_layers), n_rep=n_rep, model=model, beta=beta)
        self.token_embedding = nn.Embedding(64, 24)
        self.positional_embedding = nn.Parameter(torch.randn(10, 24) * 0.02)
        self.ln_final = nn.LayerNorm(24)
        self.text_projection = nn.Parameter(torch.randn(24, 16) * 0.05)

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype


class _MiniTextCLIP(nn.Module):
    def __init__(self, clip_model: _MiniCLIP):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = (prompts + self.positional_embedding).permute(1, 0, 2)
        x = self.transformer(x).permute(1, 0, 2)
        x = self.ln_final(x)
        return x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection


class _MiniTextMMRLpp(nn.Module):
    def __init__(self, clip_model: _MiniCLIP):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, rep_text):
        n_rep = rep_text[0].shape[0]
        eot = tokenized_prompts.argmax(dim=-1)
        x = (prompts + self.positional_embedding).permute(1, 0, 2)
        x = self.transformer([x, rep_text, 0])[0].permute(1, 0, 2)
        x = self.ln_final(x)
        return x[torch.arange(x.shape[0]), eot + n_rep] @ self.text_projection


def _mini_tokenize(prompts, context_length=10, truncate=True):
    if isinstance(prompts, str):
        prompts = [prompts]
    out = torch.zeros(len(prompts), context_length, dtype=torch.long)
    for i, s in enumerate(prompts):
        vals = [1] + [2 + (ord(ch) % 50) for ch in s[: context_length - 2]] + [63]
        out[i, : len(vals)] = torch.tensor(vals, dtype=torch.long)
    return out


class _MiniRepLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_rep = cfg.TRAINER.MMRLpp.N_REP_TOKENS
        rep_dim = cfg.TRAINER.MMRLpp.REP_DIM
        self.rep_layers_length = len(cfg.TRAINER.MMRLpp.REP_LAYERS)
        tpl = _MINI_TEMPLATES[cfg.DATASET.NAME]
        self.tokenized_prompts = _mini_tokenize([tpl.format(c) for c in classnames])
        with torch.no_grad():
            self.prompt_embeddings = clip_model.token_embedding(self.tokenized_prompts).type(clip_model.dtype)
        self.compound_rep_tokens = nn.Parameter(torch.randn(n_rep, rep_dim) * 0.05)
        self.r2v = nn.ModuleList([nn.Linear(rep_dim, 32) for _ in range(self.rep_layers_length)])
        self.r2t = nn.ModuleList([nn.Linear(rep_dim, 24) for _ in range(self.rep_layers_length)])

    def forward(self):
        return (
            [self.r2t[i](self.compound_rep_tokens) for i in range(self.rep_layers_length)],
            [self.r2v[i](self.compound_rep_tokens) for i in range(self.rep_layers_length)],
        )


class _MiniCustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.alpha = cfg.TRAINER.MMRLpp.ALPHA
        self.representation_learner = _MiniRepLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.representation_learner.tokenized_prompts
        self.register_buffer("prompt_embeddings", self.representation_learner.prompt_embeddings)
        self.image_encoder = clip_model.visual
        self.text_encoder = _MiniTextMMRLpp(clip_model)
        self.text_features_for_inference = None
        self.compound_rep_tokens_text_for_inference = None
        self.compound_rep_tokens_visual_for_inference = None

    def forward(self, image):
        rep_t, rep_v = self.representation_learner()
        tf = self.text_encoder(self.prompt_embeddings, self.tokenized_prompts, rep_t)
        img_f, img_rep = self.image_encoder([image, rep_v])
        img_f = img_f / img_f.norm(dim=-1, keepdim=True)
        img_rep = img_rep / img_rep.norm(dim=-1, keepdim=True)
        tf = tf / tf.norm(dim=-1, keepdim=True)
        logits = 100.0 * img_f @ tf.t()
        logits_rep = 100.0 * img_rep @ tf.t()
        logits_fusion = self.alpha * logits + (1.0 - self.alpha) * logits_rep
        return logits, logits_rep, logits_fusion, img_f, tf


class _MiniLoss(nn.Module):
    def __init__(self, reg_weight=1.0, alpha=0.7):
        super().__init__()
        self.reg_weight = reg_weight
        self.alpha = alpha

    def forward(self, logits, logits_rep, img_f, tf, img_clip, tf_clip, label):
        l1 = F.cross_entropy(logits, label)
        l2 = F.cross_entropy(logits_rep, label)
        r1 = 1.0 - F.cosine_similarity(img_f, img_clip, dim=1).mean()
        r2 = 1.0 - F.cosine_similarity(tf, tf_clip, dim=1).mean()
        return self.alpha * l1 + (1.0 - self.alpha) * l2 + self.reg_weight * (r1 + r2)


_MINI_TEMPLATES = {"MiniA": "a photo of a {}.", "MiniB": "a {} texture."}


def _make_mini_backbone_bundle():
    torch.manual_seed(0)
    clip_mmrl = _MiniCLIP(model="MMRLpp", rep_layers=(3, 4), n_rep=3, beta=0.7)
    clip_zs = _MiniCLIP(model="CLIP", rep_layers=(3, 4), n_rep=3, beta=0.7)
    clip_zs.load_state_dict(clip_mmrl.state_dict(), strict=False)
    for p in clip_mmrl.parameters():
        p.requires_grad_(False)
    for p in clip_zs.parameters():
        p.requires_grad_(False)
    mmrl_clip_ns = SimpleNamespace(tokenize=_mini_tokenize)
    mmrlpp_mod_ns = SimpleNamespace(
        CustomCLIP=_MiniCustomCLIP,
        MMRLpp_Loss=_MiniLoss,
        CUSTOM_TEMPLATES=dict(_MINI_TEMPLATES),
    )
    return {
        "mmrl_clip": mmrl_clip_ns,
        "mmrlpp_mod": mmrlpp_mod_ns,
        "clip_mmrlpp": clip_mmrl.eval(),
        "clip_zero_shot": clip_zs.eval(),
        "text_encoder_clip": _MiniTextCLIP(clip_zs).eval(),
        "device": torch.device("cpu"),
    }


def test_resolve_hparams_and_cosine_lr_schedule():
    import pickle

    # Verify EnsureRGB is top-level picklable for DataLoader(num_workers>0) on Python 3.13
    reloaded = pickle.loads(pickle.dumps(EnsureRGB()))
    assert isinstance(reloaded, EnsureRGB)

    hp_small = resolve_mmrlpp_hparams("EuroSAT", num_train_samples=160, seed=2)
    assert hp_small.beta == 0.2 and hp_small.reg_weight == 0.01
    assert hp_small.batch_size == 8 and hp_small.epochs == 30

    hp_air = resolve_mmrlpp_hparams("FGVCAircraft", num_train_samples=1600, seed=1)
    assert hp_air.beta == 0.9 and hp_air.reg_weight == 2.0
    assert hp_air.batch_size == 32 and hp_air.epochs == 35

    hp_large = resolve_mmrlpp_hparams("SUN397", num_train_samples=6352, seed=1)
    assert hp_large.beta == 0.5 and hp_large.reg_weight == 3.0
    assert hp_large.batch_size == 32 and hp_large.epochs == 20 and hp_large.prefix_len == 5

    assert math.isclose(compute_cosine_lr_with_warmup(0, base_lr=0.002, total_epochs=20), 1e-5)
    assert math.isclose(compute_cosine_lr_with_warmup(1, base_lr=0.002, total_epochs=20), 0.002)
    assert math.isclose(compute_cosine_lr_with_warmup(20, base_lr=0.002, total_epochs=20), 0.0, abs_tol=1e-12)


def test_frozen_prefix_matches_full_forward_and_gradients_exactly():
    bundle = _make_mini_backbone_bundle()
    hp = MMRLppHyperParams(
        dataset_name="MiniA",
        seed=1,
        beta=0.7,
        reg_weight=1.0,
        n_rep_tokens=3,
        rep_layers=(3, 4),
        rep_dim=16,
        proj_lora_dim=4,
        prec="fp32",
        input_size=(16, 16),
    )
    cfg = build_mmrlpp_cfg(hp)
    classnames = ["cat", "dog", "bird"]
    model = _MiniCustomCLIP(cfg, classnames, bundle["clip_mmrlpp"])
    freeze_non_mmrlpp_parameters(model)
    with torch.no_grad():
        model.image_encoder.B.normal_(0.0, 0.1)

    torch.manual_seed(7)
    imgs = torch.randn(4, 3, 16, 16)
    labels = torch.tensor([0, 1, 2, 1])

    # 1. Reference full end-to-end forward + backward
    clip_zs_vis = bundle["clip_zero_shot"].visual
    with torch.no_grad():
        img_clip_ref = clip_zs_vis(imgs)
        img_clip_ref = img_clip_ref / img_clip_ref.norm(dim=-1, keepdim=True)
        toks = _mini_tokenize([f"a photo of a {c}." for c in classnames])
        tf_clip_ref = bundle["text_encoder_clip"](bundle["clip_zero_shot"].token_embedding(toks), toks)
        tf_clip_ref = tf_clip_ref / tf_clip_ref.norm(dim=-1, keepdim=True)

    logits_ref, logits_rep_ref, fusion_ref, img_f_ref, tf_ref = model(imgs)
    loss_fn = _MiniLoss(reg_weight=1.0, alpha=0.7)
    loss_ref = loss_fn(logits_ref, logits_rep_ref, img_f_ref, tf_ref, img_clip_ref, tf_clip_ref, labels)
    loss_ref.backward()
    grads_ref = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}

    # 2. Fast shared-prefix forward + backward
    model.zero_grad(set_to_none=True)
    prefix_len = hp.prefix_len
    with torch.no_grad():
        vis_h = run_visual_prefix(clip_zs_vis, imgs, prefix_len)
        img_clip_fast = run_visual_suffix_clip(clip_zs_vis, vis_h, prefix_len)
        txt_h = run_text_prefix(model.text_encoder, model.prompt_embeddings, prefix_len)

    rep_t, rep_v = model.representation_learner()
    tf_fast = run_text_suffix_mmrlpp(model.text_encoder, txt_h, model.tokenized_prompts, rep_t, prefix_len, beta_override=0.7)
    img_f_fast, img_rep_fast = run_visual_suffix_mmrlpp(model.image_encoder, vis_h, rep_v, prefix_len, beta_override=0.7)
    logits_fast = 100.0 * img_f_fast @ tf_fast.t()
    logits_rep_fast = 100.0 * img_rep_fast @ tf_fast.t()
    fusion_fast = 0.7 * logits_fast + 0.3 * logits_rep_fast
    loss_fast = loss_fn(logits_fast, logits_rep_fast, img_f_fast, tf_fast, img_clip_fast, tf_clip_ref, labels)
    loss_fast.backward()

    assert torch.allclose(img_clip_ref, img_clip_fast, atol=1e-5)
    assert torch.allclose(fusion_ref, fusion_fast, atol=1e-4)
    assert torch.allclose(loss_ref, loss_fast, atol=1e-5)
    for name, g_ref in grads_ref.items():
        g_fast = dict(model.named_parameters())[name].grad
        assert torch.allclose(g_ref, g_fast, atol=1e-5), f"grad mismatch on {name}"


def test_train_checkpoint_resume_and_multi_specialist_shared_prefix_inference(tmp_path: Path):
    bundle = _make_mini_backbone_bundle()
    torch.manual_seed(11)
    train_x = torch.randn(12, 3, 16, 16)
    train_y = torch.tensor([0, 1, 2] * 4)
    eval_x = torch.randn(6, 3, 16, 16)
    eval_y = torch.tensor([0, 1, 2, 0, 1, 2])
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=4, shuffle=True)
    eval_loader = DataLoader(TensorDataset(eval_x, eval_y), batch_size=3, shuffle=False)

    specs_info = [("MiniA", 0.2, ["cat", "dog", "bird"]), ("MiniB", 0.9, ["stripe", "dot", "grid"])]
    ckpt_paths = {}
    for ds_name, beta_val, classes in specs_info:
        hp = MMRLppHyperParams(
            dataset_name=ds_name,
            seed=1,
            beta=beta_val,
            reg_weight=0.5,
            n_rep_tokens=3,
            rep_layers=(3, 4),
            rep_dim=16,
            proj_lora_dim=4,
            lr=0.01,
            epochs=2,
            batch_size=4,
            prec="fp32",
            input_size=(16, 16),
        )
        ckpt_dir = tmp_path / ds_name
        res1 = train_mmrlpp_specialist(
            bundle,
            dataset_name=ds_name,
            classnames=classes,
            train_loader=train_loader,
            hparams=hp,
            checkpoint_dir=ckpt_dir,
            eval_loader=eval_loader,
            verbose=False,
        )
        assert res1["skipped"] is False
        assert (ckpt_dir / "mmrlpp_trainable.pt").exists()
        assert (ckpt_dir / "sentry_done.json").exists()
        assert res1["metadata"]["own_test_acc"] is not None

        # Resume skip check
        res2 = train_mmrlpp_specialist(
            bundle,
            dataset_name=ds_name,
            classnames=classes,
            train_loader=train_loader,
            hparams=hp,
            checkpoint_dir=ckpt_dir,
            verbose=False,
        )
        assert res2["skipped"] is True
        ckpt_paths[ds_name] = ckpt_dir / "mmrlpp_trainable.pt"

    # Load both specialists with distinct betas into shared-prefix batched inference
    inf_bundles = {
        name: load_inference_bundle_from_checkpoint(bundle, path)
        for name, path in ckpt_paths.items()
    }
    batched = infer_many_specialists_shared_prefix(
        bundle, eval_loader, inf_bundles, return_cls_logits=True
    )
    assert torch.equal(batched["labels"], eval_y)
    for name in ckpt_paths:
        assert batched["logits_fusion"][name].shape == (6, 3)
        assert batched["logits_cls"][name].shape == (6, 3)

    # Verify override_classnames cleanly changes output class count (for Stage 4 G-B2N)
    expanded = load_inference_bundle_from_checkpoint(
        bundle, ckpt_paths["MiniA"], override_classnames=["cat", "dog", "bird", "fox", "wolf"]
    )
    assert expanded.text_features.shape[0] == 5
