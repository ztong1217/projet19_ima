# GANSpace — Notebook Walkthrough

> Companion document to `ganspace.ipynb`.
> Project 19 — Face Editing via Latent Code Manipulation (Télécom Paris, 2026).

---

## 1. What is GANSpace and why we use it

**GANSpace** (Härkönen, Hertzmann, Lehtinen & Paris, *NeurIPS 2020*) is an
**unsupervised** way to discover semantically meaningful edit directions in
the latent space of a pretrained GAN. Concretely:

1. Sample many latent codes $z \sim \mathcal{N}(0,I)$.
2. Push them through the **first** "fanned-out" stage of the generator
   (the mapping network in StyleGAN, or the `formatLayer` in PGAN), to obtain
   activations $u_i \in \mathbb{R}^d$.
3. Compute **PCA** on the stack of $u_i$. Each principal component $v_k$
   is an edit direction.
4. To edit an image: take its activation $u$, add $\alpha\sigma_k v_k$,
   resume the forward pass. The image changes along a meaningful axis.

This complements **InterFaceGAN** (the other method in our project):

| | InterFaceGAN | GANSpace |
|---|---|---|
| Supervision | requires attribute labels | none |
| Number of directions | one per labeled attribute | as many as the latent dimension |
| What it gives you | "the gender axis" | "the axes the model varies the most along" |
| Best when … | you know exactly what you want to change | you want to *discover* what is editable |

---

## 2. Why PGAN (CelebA-HQ 256) and not StyleGAN2 in this notebook

StyleGAN2 inference on a laptop CPU is impractical (it needs CUDA and custom
ops). **PGAN-celebAHQ-256** has the same architectural ingredient that
GANSpace needs — a single linear stage that lifts $z\in\mathbb{R}^{512}$ into a
higher-dimensional feature map — runs on CPU at ~0.15 s per image, and its
pretrained weights download cleanly from `torch.hub`. The algorithm we
implement is **exactly the GANSpace recipe**, so it transfers line-by-line to
StyleGAN2 when we move to GPU later.

| Stage | StyleGAN(2) | PGAN (here) |
|---|---|---|
| Sample | $z \sim \mathcal{N}(0,I)$ | same |
| Lift   | $w = f_\text{map}(z) \in \mathbb{R}^{512}$ | $u = \text{LReLU}(W_\text{fmt}\,\hat z) \in \mathbb{R}^{8192}$ |
| PCA on | $w$ | $u$ |
| Edit   | $w \mathrel{+}= \alpha\sigma_k v_k$ | $u \mathrel{+}= \alpha\sigma_k v_k$ |
| Resume | from $w$ through synthesis | from $u$ through conv stack |

---

## 3. Notebook structure (section by section)

The notebook (`ganspace.ipynb`) has 11 numbered sections. Below is what each
does and how to read its output.

### §1 Setup
Imports, sets seeds, picks CPU. Nothing surprising — but the seeds matter:
**every figure in the notebook is reproducible** with the same seed.

### §2 Load the pretrained PGAN
Pulls `celebAHQ-256` via `torch.hub`. Two important details:

- We freeze the generator (`requires_grad_(False)`) — no training, only inference.
- We expose `model.config.noiseVectorDim` ($=512$) and `netG.formatLayer`
  (the `Linear(512→8192)` that we will PCA-analyze).

**Compatibility patch.** Older `pytorch_GAN_zoo` code passes `betas=[…, …]` as a
*list* to `torch.optim.Adam`, which recent PyTorch rejects. If you hit
`ValueError: betas must be either both floats or both Tensors`, run:

```bash
sed -i '' 's/betas=\[0, 0\.99\]/betas=(0.0, 0.99)/g' \
  ~/.cache/torch/hub/facebookresearch_pytorch_GAN_zoo_hub/models/progressive_gan.py
```

(The notebook documents this too.)

### §3 Sanity check — 8 random faces
A 2×4 grid of unconditional samples. This only verifies the model is loaded
correctly; nothing GANSpace-specific yet.

### §4 Custom forward pass — the key engineering step
We re-implement `GNet.forward(z)` ourselves so we can:

1. **Read** the post-`formatLayer` activation $u \in \mathbb{R}^{8192}$
   (`first_layer_activation(z)`).
2. **Inject** an additive edit at that exact point and resume the forward
   pass (`generate_from_z(z, edit_u=…)`).

The implementation mirrors the stock generator line by line. The notebook
includes a **bit-exact equality check** against `model.test(z)`:

```
max |custom - stock|  = 0.00e+00
Sanity check passed.
```

This is important: it proves the only thing our custom forward changes is
that it lets us *add* `edit_u`. Everything else is identical.

### §5 Collect layer-1 activations
Sample $N = 4096$ latents, push through `first_layer_activation`, stack into
a `(4096, 8192)` float32 tensor. Runs in ~0.1 s on CPU because we only
evaluate a single linear layer.

### §6 PCA via SVD
We center the activations and call `torch.linalg.svd`. The right-singular
vectors $V$ are the principal components; per-PC standard deviations are
$\sigma_k = s_k/\sqrt{N-1}$. The reported cumulative variance is roughly:

| #PCs | cum. variance |
|---:|---:|
| 8 | 18% |
| 16 | 26% |
| 32 | 33% |
| 64 | 42% |
| 128 | 53% |

i.e. there is no sharp elbow — the variance is spread across hundreds of
directions, which matches what GANSpace report for PGAN/BigGAN.

### §7 Edit grid along the top 9 PCs
A 9×5 grid, rows = PCs (1, 2, 3, 4, 5, 6, 8, 10, 13), columns = $\alpha \in
\{-3, -1.5, 0, +1.5, +3\}\,\sigma_k$. Reading this grid:

- **Middle column** (α = 0) is the **same base face** in every row. If it
  isn't, the edit injection is wrong.
- Each row shows what *one* PC does. PC 1 typically yields a strong
  gender/ethnicity sweep; PC 2 a pose-and-lighting shift; later PCs become
  finer (hat, hair color, smile).

### §8 Fine sweep along one PC
9 evenly-spaced αs from $-3\sigma$ to $+3\sigma$, all along PC 1. Lets you
see whether the change is *smooth* (it should be) and whether the face
"falls off the manifold" near the extremes ($\pm 3\sigma$ already shows mild
artifacts on PGAN, which is normal).

### §9 Cross-identity check
The same PC applied to **4 fresh identities**. If the direction is genuinely
semantic and *global*, the same edit should produce a consistent change
across different starting faces. This is the cleanest evidence that we have
discovered a real axis of variation, not a per-face accident.

### §10 Save the PCA artifact
Persists `(components[:128], mean, sigmas[:128])` to `ganspace_pca.npz`
(~4 MB). Everything you need to re-do any edit later, with **no
re-sampling**, is in that file plus the pretrained PGAN weights.

### §11 Discussion
Math, limitations (entanglement of the top PCs, weakness of PGAN vs. StyleGAN2),
and the connection back to InterFaceGAN.

---

## 4. How to run / reproduce

```bash
# from the project directory
pip install torch torchvision matplotlib numpy nbformat ipykernel
jupyter nbconvert --to notebook --execute --inplace ganspace.ipynb
```

Cold-cache wall-clock on a recent Mac (CPU, no GPU): **~1 min**, dominated by

- model+weights download (~15 s, first run only);
- the 4096×8192 SVD (~7 s);
- generating ~70 edited images (~30 s).

All cell outputs are committed in the notebook for offline review.

---

## 5. Files produced

| File | What it is |
|---|---|
| `ganspace.ipynb` | The runnable notebook with cached outputs. |
| `ganspace_pca.npz` | `components[:128]`, `mean`, `sigmas[:128]` — enough to recreate any edit. |
| `ganspace_explanation.md` | This document. |

---

## 6. Where this fits in the project

This notebook closes Phase 3's **GANSpace** task on a CPU-only setup. The
remaining items in the project roadmap are:

- Re-run the same GANSpace algorithm on **StyleGAN2-FFHQ** when GPU access is
  available (the notebook explicitly describes the two-line substitution).
- Carry the resulting top PCs into the **comparison with InterFaceGAN**
  (Phase 4), focusing on whether the supervised directions can be found
  among the top GANSpace PCs, and whether GANSpace surfaces axes that no
  attribute label covers.
- Add **layerwise editing** (Section 4 of the GANSpace paper) — apply each
  PC only at a chosen range of synthesis resolutions — once on StyleGAN2,
  where the resolution hierarchy is clean.

---

## 7. Reference

> Härkönen, E., Hertzmann, A., Lehtinen, J., Paris, S.
> *GANSpace: Discovering Interpretable GAN Controls.* NeurIPS 2020.
> [arXiv:2004.02546](https://arxiv.org/abs/2004.02546)
