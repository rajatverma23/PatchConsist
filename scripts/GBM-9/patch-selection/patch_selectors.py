import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

class BasePatchSelector:
    """Abstract base class for patch selection strategies."""
    def __init__(self, name="base"):
        self.name = name

    def select_patches(self, p_global, patch_tokens, image_paths=None, head=None, s=64, dino_model=None, raw_tensors=None):
        """
        Args:
            p_global: [B, C] global class probabilities
            patch_tokens: [B, 256, 768] spatial patch embeddings
            image_paths: list of B image paths (for pixel-level selectors)
            head: linear classification head h_phi (for entropy selector)
            s: number of patches to select (default 64)
            dino_model: DINOv2 model (for attention selector)
            raw_tensors: [B, 3, 224, 224] input image tensors
        Returns:
            sampled_patches: [B, s, 768] selected patch embeddings
            selected_indices: [B, s] selected spatial indices in [0, 255]
        """
        raise NotImplementedError

class RandomPatchSelector(BasePatchSelector):
    """Candidate 1 (Baseline Control): Uniform random patch sampling without replacement."""
    def __init__(self):
        super().__init__(name="Uniform Random (Baseline)")

    def select_patches(self, p_global, patch_tokens, image_paths=None, head=None, s=64, dino_model=None, raw_tensors=None):
        B, N, D = patch_tokens.shape
        device = patch_tokens.device
        indices = torch.stack([torch.randperm(N, device=device)[:s] for _ in range(B)], dim=0) # [B, s]
        sampled_patches = torch.gather(patch_tokens, 1, indices.unsqueeze(-1).expand(-1, -1, D))
        return sampled_patches, indices

class EmbeddingNormSelector(BasePatchSelector):
    """Candidate 2: Select top-s patches with highest L2 feature norm."""
    def __init__(self):
        super().__init__(name="Patch Embedding L2 Norm")

    def select_patches(self, p_global, patch_tokens, image_paths=None, head=None, s=64, dino_model=None, raw_tensors=None):
        B, N, D = patch_tokens.shape
        norms = torch.norm(patch_tokens, p=2, dim=-1) # [B, 256]
        _, indices = torch.topk(norms, k=s, dim=-1, largest=True) # [B, s]
        sampled_patches = torch.gather(patch_tokens, 1, indices.unsqueeze(-1).expand(-1, -1, D))
        return sampled_patches, indices

class EntropyFilteringSelector(BasePatchSelector):
    """Candidate 3: Select top-s patches with lowest prediction entropy under head h_phi."""
    def __init__(self):
        super().__init__(name="Patch Prediction Entropy (Lowest)")

    def select_patches(self, p_global, patch_tokens, image_paths=None, head=None, s=64, dino_model=None, raw_tensors=None):
        B, N, D = patch_tokens.shape
        flat = patch_tokens.reshape(B * N, D)
        with torch.no_grad():
            if hasattr(head, "forward_patch"):
                logits = head.forward_patch(flat)
            else:
                logits = head(flat)
            probs = F.softmax(logits, dim=-1).reshape(B, N, -1) # [B, 256, C]
            eps = 1e-7
            entropy = -torch.sum(probs * torch.log(torch.clamp(probs, min=eps)), dim=-1) # [B, 256]
        # Lowest entropy -> most confident/informative
        _, indices = torch.topk(entropy, k=s, dim=-1, largest=False) # [B, s]
        sampled_patches = torch.gather(patch_tokens, 1, indices.unsqueeze(-1).expand(-1, -1, D))
        return sampled_patches, indices

class CLSAttentionSelector(BasePatchSelector):
    """Candidate 4: Select top-s patches receiving highest self-attention from [CLS] token."""
    def __init__(self):
        super().__init__(name="DINOv2 CLS Attention Map")

    def select_patches(self, p_global, patch_tokens, image_paths=None, head=None, s=64, dino_model=None, raw_tensors=None):
        B, N, D = patch_tokens.shape
        device = patch_tokens.device
        if dino_model is not None and raw_tensors is not None:
            # Capture last attention layer
            captured = {}
            def hook_fn(m, i, o):
                captured['input'] = i[0]
            handle = dino_model.blocks[-1].attn.register_forward_hook(hook_fn)
            with torch.no_grad():
                _ = dino_model(raw_tensors.to(device))
            handle.remove()
            inp = captured['input']
            attn = dino_model.blocks[-1].attn
            qkv = attn.qkv(inp).reshape(B, N + 1, 3, attn.num_heads, D // attn.num_heads).permute(2, 0, 3, 1, 4)
            q, k = qkv[0], qkv[1]
            attn_weights = (q @ k.transpose(-2, -1)) * attn.scale
            attn_probs = attn_weights.softmax(dim=-1)
            cls_attn = attn_probs[:, :, 0, 1:].mean(dim=1) # [B, 256]
            _, indices = torch.topk(cls_attn, k=s, dim=-1, largest=True)
        else:
            # Fallback to feature norm if raw_tensors not passed
            norms = torch.norm(patch_tokens, p=2, dim=-1)
            _, indices = torch.topk(norms, k=s, dim=-1, largest=True)

        sampled_patches = torch.gather(patch_tokens, 1, indices.unsqueeze(-1).expand(-1, -1, D))
        return sampled_patches, indices

class PixelDensitySelector(BasePatchSelector):
    """Candidate 5: Select patches with optimal ink text density (penalizing empty parchment & full saturation)."""
    def __init__(self, target_density=0.35, sigma=0.20):
        super().__init__(name="Pixel-Level Ink Density Prior")
        self.target = target_density
        self.sigma = sigma
        self._cache = {}

    def _compute_image_density_scores(self, img_path):
        if img_path in self._cache:
            return self._cache[img_path]
        try:
            img = Image.open(img_path).convert('L').resize((224, 224))
            arr = np.array(img)
            thresh = threshold_otsu(arr)
            ink_binary = (arr < thresh).astype(np.float32)
            scores = []
            for r in range(16):
                for c in range(16):
                    patch = ink_binary[r*14:(r+1)*14, c*14:(c+1)*14]
                    d = patch.mean()
                    if d < 0.05 or d > 0.90:
                        score = 0.0
                    else:
                        score = np.exp(-((d - self.target) ** 2) / (2 * (self.sigma ** 2)))
                    scores.append(score)
            scores = np.array(scores, dtype=np.float32)
        except Exception:
            scores = np.ones(256, dtype=np.float32)
        self._cache[img_path] = scores
        return scores

    def select_patches(self, p_global, patch_tokens, image_paths=None, head=None, s=64, dino_model=None, raw_tensors=None):
        B, N, D = patch_tokens.shape
        device = patch_tokens.device
        all_indices = []
        for b in range(B):
            if image_paths and b < len(image_paths):
                scores = self._compute_image_density_scores(image_paths[b])
                top_idx = np.argsort(scores)[-s:]
            else:
                top_idx = np.random.choice(N, s, replace=False)
            all_indices.append(torch.tensor(top_idx, device=device))
        indices = torch.stack(all_indices, dim=0) # [B, s]
        sampled_patches = torch.gather(patch_tokens, 1, indices.unsqueeze(-1).expand(-1, -1, D))
        return sampled_patches, indices

class SkeletonizationSelector(BasePatchSelector):
    """Candidate 6: Select patches with highest morphological skeleton & stroke junction complexity."""
    def __init__(self):
        super().__init__(name="Morphological Skeletonization & Junctions")
        self._cache = {}

    def _compute_image_skel_scores(self, img_path):
        if img_path in self._cache:
            return self._cache[img_path]
        try:
            img = Image.open(img_path).convert('L').resize((224, 224))
            arr = np.array(img)
            thresh = threshold_otsu(arr)
            ink_binary = arr < thresh
            skel = skeletonize(ink_binary)
            scores = []
            for r in range(16):
                for c in range(16):
                    patch_skel = skel[r*14:(r+1)*14, c*14:(c+1)*14]
                    # Score = total centerline stroke length
                    scores.append(float(patch_skel.sum()))
            scores = np.array(scores, dtype=np.float32)
        except Exception:
            scores = np.ones(256, dtype=np.float32)
        self._cache[img_path] = scores
        return scores

    def select_patches(self, p_global, patch_tokens, image_paths=None, head=None, s=64, dino_model=None, raw_tensors=None):
        B, N, D = patch_tokens.shape
        device = patch_tokens.device
        all_indices = []
        for b in range(B):
            if image_paths and b < len(image_paths):
                scores = self._compute_image_skel_scores(image_paths[b])
                top_idx = np.argsort(scores)[-s:]
            else:
                top_idx = np.random.choice(N, s, replace=False)
            all_indices.append(torch.tensor(top_idx, device=device))
        indices = torch.stack(all_indices, dim=0) # [B, s]
        sampled_patches = torch.gather(patch_tokens, 1, indices.unsqueeze(-1).expand(-1, -1, D))
        return sampled_patches, indices

class DensityEntropyHybridSelector(BasePatchSelector):
    """Candidate 7 (Hybrid): Combines pixel-level stroke density prior + model prediction certainty."""
    def __init__(self, density_selector=None):
        super().__init__(name="Hybrid (Pixel Density + Entropy Certainty)")
        self.density_selector = density_selector or PixelDensitySelector()

    def select_patches(self, p_global, patch_tokens, image_paths=None, head=None, s=64, dino_model=None, raw_tensors=None):
        B, N, D = patch_tokens.shape
        device = patch_tokens.device
        flat = patch_tokens.reshape(B * N, D)
        with torch.no_grad():
            if hasattr(head, "forward_patch"):
                logits = head.forward_patch(flat)
            else:
                logits = head(flat)
            probs = F.softmax(logits, dim=-1).reshape(B, N, -1)
            eps = 1e-7
            entropy = -torch.sum(probs * torch.log(torch.clamp(probs, min=eps)), dim=-1).cpu().numpy() # [B, 256]

        all_indices = []
        for b in range(B):
            if image_paths and b < len(image_paths):
                density_scores = self.density_selector._compute_image_density_scores(image_paths[b])
                # Combined score: high density score * low entropy (inv entropy)
                inv_entropy = 1.0 / (entropy[b] + 1e-5)
                # Normalize both to [0, 1]
                d_norm = (density_scores - density_scores.min()) / (density_scores.max() - density_scores.min() + 1e-6)
                e_norm = (inv_entropy - inv_entropy.min()) / (inv_entropy.max() - inv_entropy.min() + 1e-6)
                combined = 0.5 * d_norm + 0.5 * e_norm
                top_idx = np.argsort(combined)[-s:]
            else:
                top_idx = np.random.choice(N, s, replace=False)
            all_indices.append(torch.tensor(top_idx, device=device))

        indices = torch.stack(all_indices, dim=0)
        sampled_patches = torch.gather(patch_tokens, 1, indices.unsqueeze(-1).expand(-1, -1, D))
        return sampled_patches, indices


class LegacyRandomWithReplacementSelector(BasePatchSelector):
    """Reproduces GBM-9's pre-refactor inline sampling exactly: one shared set of s indices
    drawn WITH replacement for the whole batch (not per-image), CPU-generate then move to
    device. GBM-9-only -- not part of DTD's selector family, exists purely so the default
    --patch_selector reproduces today's exact numeric behavior."""
    def __init__(self):
        super().__init__(name="Legacy Random-with-Replacement (pre-refactor)")

    def select_patches(self, p_global, patch_tokens, image_paths=None, head=None,
                        s=64, dino_model=None, raw_tensors=None):
        B, N, D = patch_tokens.shape
        idx_1d = torch.randint(0, N, (s,)).to(patch_tokens.device)
        sampled = patch_tokens[:, idx_1d, :]
        indices = idx_1d.unsqueeze(0).expand(B, -1)
        return sampled, indices
