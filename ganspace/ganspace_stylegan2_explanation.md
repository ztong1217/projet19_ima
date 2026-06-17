# GANSpace on StyleGAN2-FFHQ — Notebook Walkthrough

> Companion document to `ganspace_stylegan2.ipynb`.
> Project 19 — Face Editing via Latent Code Manipulation (Télécom Paris, 2026).

This notebook reproduces **Figure 7 of Härkönen et al. (NeurIPS 2020)** on NVIDIA-pretrained
**StyleGAN2-FFHQ-1024**, running on Apple MPS in about 15 s end-to-end. It is the
canonical GANSpace setup: PCA on the StyleGAN $W$ space, with both **full-W** edits and
**layerwise** edits.

---

## 1. What changed vs. the first version (and why)

The first iteration of this notebook produced edits that were noticeably worse than the
GANSpace paper — entangled axes, off-manifold faces at the extremes, and an unphotogenic base
subject. The v2 notebook fixes all four root causes:

| Lever | v1 (rough) | v2 (paper-quality) | Effect |
|---|---|---|---|
| Sample size N | 10 000 | **500 000** | The first ~10 PCs were already stable at N=10 000, but the directions of PCs 10–50 were noisy — too noisy to find clean *layerwise* edits. N=500 000 stabilizes the full top-64 basis at ~5 s extra compute. |
| α range | ±3σ in 5 steps | **±2σ in 7 steps** (paper grid) | FFHQ-StyleGAN2 starts to leave the realistic-face manifold past ±2σ. Tighter range = every edited frame stays photorealistic. |
| Base face | random seed=42 (off-center adult with mic) | **seed=3 (centered young subject)** | PC directions are global, but the *visual demonstration* depends on the base face. A centered, neutral subject lets the edit dominate the frame instead of competing with subject artifacts. |
| Edit layout | top-9 PCs × ±3σ on full-W | **3 full-W rows + 3 layerwise rows** in the paper-Fig. 7 layout | The previous panel showed entangled edits only. The new panel shows both **entanglement** (rows 1–3) and **the layerwise disentanglement that fixes it** (rows 4–6) — the paper's main contribution. |

**The single most important change** is the new edit panel (§6 of the notebook). It directly
shows the GANSpace paper's headline result: the same PC (PC 2), when injected at *all 18
layers* (row 2) entangles head rotation with a gender shift, but when injected *only at the
three coarsest layers* (row 4) becomes a **clean rotation with identity preserved**. The
direction in $\mathbb{R}^{512}$ is identical; only its injection site in the synthesis network
changes.

---

## 2. The GANSpace recipe on StyleGAN, in one paragraph

1. Sample $N = 500\,000$ latents $z_i \sim \mathcal{N}(0, I_{512})$ (no truncation).
2. Push each through the **mapping network**: $w_i = f_\text{map}(z_i) \in \mathbb{R}^{512}$.
3. Compute PCA on the stack $\{w_i\}_{i=1}^N$: the right singular vectors of $W - \bar W$ are
   the edit directions; per-PC standard deviations $\sigma_k = s_k/\sqrt{N-1}$ are the natural
   step units.
4. To edit $G(z_0)$: compute $w_0 = f_\text{map}(z_0)$, broadcast to 18 style inputs
   $w_0^{(0)},\dots,w_0^{(17)}$, and add $\alpha\sigma_k v_k$ to **the chosen subset** of those
   layers. Synthesize.

That subset is the whole game: editing all 18 layers gives a *strong but entangled* shift;
editing layers 0–2 gives a *coarse-only* shift (pose, face shape); editing 8–17 gives a
*fine-only* shift (color, lighting). See §6 of the notebook.

---

## 3. Hardware — why MPS, and the one pitfall

StyleGAN2-FFHQ-1024 is too slow on CPU for an interactive notebook (~130 s per image). On
Apple Silicon with PyTorch MPS:

- Warmup: ~3 s
- Steady-state: ~30 ms per 1024² image (≈4000× speedup over CPU)

**MPS pitfall.** Non-divisible `adaptive_avg_pool2d` is unimplemented on MPS
(PyTorch issue #96056). Our display helper downsamples 1024 → 256/384, which is non-divisible.
The notebook moves the tensor to CPU before resize — display only, not in any hot path.

---

## 4. Notebook section-by-section

### §1 Setup
Clones NVIDIA's `stylegan2-ada-pytorch` to `/tmp/stylegan2-ada-pytorch` on first run,
installs `click` and `requests` if missing, and picks `mps → cuda → cpu` in that order.

### §2 Load the pretrained generator
Downloads the 380 MB `ffhq.pkl` once (cached under `/tmp/sg2_cache`). Restores a `Generator`
with `z_dim=512, w_dim=512, num_ws=18, res=1024`.

### §3 Sanity check
2 × 4 grid of random ψ=0.7 samples — visual confirmation the model is loaded.

### §4 Sample 500 000 W codes + SVD
- 500 K mapping calls in ~1.5 s on MPS.
- Single SVD on `(500 000, 512)` in ~3.5 s.
- Cumulative explained variance: **top-8 → 46 %, top-32 → 70 %, top-64 → 79 %**.

### §5 Base-face picker
A 4 × 5 sheet of candidate base faces from seeds 0–19. The notebook hard-locks seed = 3, which
gives a centered young subject closest to the paper's Fig. 7 base. **You can swap to any seed
that you find visually nicer**; the PCs are global and unaffected.

### §6 Paper Fig. 7 reproduction — the headline figure
A 6 × 7 grid:

| Row | PC | Layer range | Effect |
|---|---|---|---|
| 1 | PC 1 | all (0–17)  | gender (broad axis) |
| 2 | PC 2 | all (0–17)  | rotate + gender (entangled) |
| 3 | PC 3 | all (0–17)  | rotate + age + gender + background (heavily entangled) |
| 4 | PC 2 | coarse (0–2) | **pure rotation, identity preserved** |
| 5 | PC 6 | mid-fine (7–8) | hair color |
| 6 | PC 7 | fine (8–17) | **lighting only, identity preserved** |

The middle column ($\alpha=0$) is the unedited base face — identical across all six rows.
This visually confirms the edit injection is correct.

### §7 Cross-identity consistency check
Same PC (PC 1) applied to 4 fresh identities at $\{-2,\,0,\,+2\}\sigma$. If a direction is
genuinely an axis of variation, the same shift should produce a *consistent* semantic change
across unrelated faces — which it does.

### §8 Layerwise editing panel
For a chosen PC, three signs $\{-1, 0, +1\}$ at four layer ranges (`all / coarse / mid / fine`).
A focused side-by-side of the same disentanglement story as §6 rows 2 vs 4.

### §9 Save the PCA artifact
`ganspace_stylegan2_pca.npz` ≈ 130 KB: top-64 components, the $W$ mean, and the per-PC σ's.
With this file plus the pretrained pickle you can redo any edit later without re-sampling.

### §10 Discussion
The "what changed vs v1" table above, restated with intuition.

---

## 5. How to run

```bash
pip install torch torchvision matplotlib numpy click requests nbformat ipykernel
jupyter nbconvert --to notebook --execute --inplace ganspace_stylegan2.ipynb
```

End-to-end wall-clock on M-series MPS:

| Phase | Time |
|---|---|
| Clone NVLabs repo (one-time) | ~3 s |
| Download FFHQ pickle (one-time) | ~15 s |
| Load + move to MPS | ~0.2 s |
| Sample 500 K W codes | ~1.5 s |
| SVD (500 000 × 512) | ~3.5 s |
| Generate ~70 edited 1024² images | ~5 s |
| **Total (warm cache)** | **~15 s** |

---

## 6. Files produced

| File | Size | What it is |
|---|---:|---|
| `ganspace_stylegan2.ipynb`          | ~10 MB | Runnable notebook with cached outputs |
| `ganspace_stylegan2_pca.npz`        | ~130 KB | `components[:64]`, `mean`, `sigmas[:64]` |
| `ganspace_stylegan2_explanation.md` | — | This document |

The notebook also creates `/tmp/stylegan2-ada-pytorch/` and `/tmp/sg2_cache/` — both outside
the project directory.

---

## 7. Comparison with the PGAN notebook

The two notebooks deliberately run the same algorithm so the project report can compare them:

| Observation | PGAN | StyleGAN2-FFHQ |
|---|---|---|
| Sample size N | 4 096 | 500 000 |
| PCA dimension | 8 192 | 512 |
| SVD time | ~7 s | ~3.5 s |
| Per-image generation | ~0.15 s (CPU) | ~0.03 s (MPS) / ~130 s (CPU) |
| Top-8 explained variance | 18 % | **46 %** |
| Top-32 explained variance | 33 % | **70 %** |
| Interpretability of PC 1 | mixed identity/pose | clean gender axis |
| Layerwise editing | not applicable | clean disentanglement |
| Image quality at ±2σ | mild artifacts | photorealistic |

The headline finding from this comparison — and the answer to "is GANSpace worth doing on
StyleGAN over PGAN?" — is **yes, by a wide margin**: the same algorithm produces qualitatively
different results because the target space ($W$) is qualitatively different from PGAN's first
conv activation.

---

## 8. Where this fits in the project plan

- **Phase 3 task: implement GANSpace.** ✅ Completed by this notebook at paper quality.
- **Phase 4 task: compare InterFaceGAN vs. GANSpace.** Open. Two concrete sub-tasks:
  1. Project each InterFaceGAN supervised direction (e.g. the smile-SVM normal in $W$) onto
     the top-32 GANSpace basis. Does GANSpace cover it?
  2. For each top GANSpace PC, try to caption it (manual or via a face-attribute classifier on
     the swept images). Build a table mapping PC index → attribute, and compare against the
     InterFaceGAN attribute list.
- **Phase 4 task: layerwise editing.** §6 and §8 give the framework. The clean next step is
  to search for the (PC, layer-range) pair that gives the cleanest **smile** and **age** edits
  (we already found rotation, hair color, and lighting). That becomes the project's pretty
  headline figure.

---

## 9. Reference

> Härkönen, E., Hertzmann, A., Lehtinen, J., Paris, S.
> *GANSpace: Discovering Interpretable GAN Controls.* NeurIPS 2020.
> [arXiv:2004.02546](https://arxiv.org/abs/2004.02546)

> Karras, T., Laine, S., Aittala, M., Hellsten, J., Lehtinen, J., Aila, T.
> *Analyzing and Improving the Image Quality of StyleGAN.* CVPR 2020.
> [arXiv:1912.04958](https://arxiv.org/abs/1912.04958)
