# GANSpace on a Real Photograph — Notebook Walkthrough

> Companion document to `ganspace_realimage.ipynb`.
> Project 19 — Face Editing via Latent Code Manipulation (Télécom Paris, 2026).

This notebook closes the loop on the StyleGAN2 / GANSpace pipeline: instead of starting from a
random latent $z_0$, we **project a real photograph** (`target.jpg`) into StyleGAN2's $W$
space and then apply the same paper-Fig. 7 edits we built in `ganspace_stylegan2.ipynb`.

---

## 1. The two-step recipe

### Step A — W projection (NVIDIA's `projector.py`, adapted to MPS)

The pretrained generator does not know your photo. To edit it, we have to find a $w \in
\mathbb{R}^{512}$ such that $G(w)$ looks like your photo. This is an **optimization**:

$$
w^* \;=\; \arg\min_{w \in \mathbb{R}^{512}} \;
\underbrace{\big\| \mathrm{VGG}_{16}\big(G(w)\big) - \mathrm{VGG}_{16}(x_\text{target}) \big\|_2^2}_{\text{LPIPS-style perceptual loss}}
\;+\; \lambda \cdot \underbrace{\mathcal{R}_\text{noise}}_{\text{noise reg}}
$$

Important choices, all from NVIDIA's `projector.py`:

- **Single 512-dim w** (not W+): the same $w$ is broadcast to all 18 style inputs.
  This is the **most editable** representation, because the optimum stays close to the
  natural $W$ distribution. The cost is that the reconstruction is "FFHQ-smoothed" — see §3 below.
- **VGG16 perceptual features**: the loss is the squared L2 distance of LPIPS-calibrated
  VGG16 activations between the synthesis and the target, downsampled to 256². A pixel-L2
  loss alone gives blurry-but-locally-correct results; perceptual loss gives sharper, more
  identity-preserving results.
- **Noise-buffer regularization**: StyleGAN's synthesis network has per-pixel noise inputs.
  If we let those float freely they can "cheat" the loss by drawing the target image directly
  into the noise. The regularizer penalizes correlated patterns in the noise buffers, which
  forces $w^*$ to carry the burden of reconstruction.
- **Adam, 500 steps, LR cosine schedule, noise ramp on $w$** during the first 75 % of steps.

On Apple MPS:

| Stage | Time |
|---|---:|
| 1024² synthesis forward | ~30 ms |
| VGG16 forward on 256² | ~5 ms |
| backward | ~250 ms |
| **per step** | **~290 ms** |
| 500 steps | **~150 s** |

### Step B — GANSpace edit (re-use the existing PCA artifact)

The GANSpace PCA basis is a property of the generator's $W$ space, **not** of any particular
face. We load the 64-component basis we already computed in `ganspace_stylegan2.ipynb` (500 K
samples, no truncation) and re-use it as-is. Editing is identical to the previous notebook:

$$ w' = w^* + \alpha\,\sigma_k\,v_k, \qquad x' = G_\text{synth}(w') $$

with full-W edits *or* layerwise edits exactly as before.

---

## 2. Notebook section-by-section

1. **Setup** — clone NVLabs repo, install `click` and `requests` if missing, pick MPS/CUDA/CPU.
2. **Load StyleGAN2-FFHQ** — same 380 MB pickle as the synthetic notebook.
3. **Preprocess target** — center-crop to square, LANCZOS resize to 1024². Your photo is
   already a roughly-frontal centered headshot, so no facial alignment (dlib landmarks) is needed.
4. **Load VGG16** — NVIDIA's TorchScript checkpoint, ~50 MB, cached under `/tmp/sg2_cache`.
5. **W stats** — sample 10 000 z, push through mapping, compute $\bar w$ and $\sigma_w$.
6. **Project** — the 500-step Adam loop described above. Prints a status line every 50 steps.
7. **Reconstruction quality** — side-by-side: target vs $G(w^*)$ vs the log-loss curve. Also
   saves `projected_w.npy` so you can rerun edits without rerunning the projection.
8. **Load PCA artifact** — `ganspace_stylegan2_pca.npz` (130 KB, 64×512 components + mean + sigmas).
9. **Paper Fig. 7 reproduction on YOUR face** — the 6×7 grid (3 full-W rows + 3 layerwise rows).
   The middle column is the reconstruction; the other columns are edits along the PC axes.
10. **Cross-PC sweep** — same face, top-10 PCs at ±2σ full-W. Useful for finding which PCs
    happen to control which attributes for *this particular* identity.
11. **Notes & limitations** — the W-vs-W+ tradeoff, alignment, projection step budget.

---

## 3. The "FFHQ-smoothing" effect — what to expect

Run §7. The reconstruction will:

- **Match identity well** — face shape, eye color, hair color, age, expression, lighting.
- **Lose fine detail** — pores, freckles, asymmetries, hair-strand texture, micro-shadows.
- **Look more "polished"** — slightly more symmetric, smoother skin, eyes more saturated.

This is a structural property of W projection, not a bug. The $W$ space is 512-dimensional;
the target image has ~1 M pixels of detail. The optimization keeps $w^*$ on (or very near) the
natural $W$ manifold, where FFHQ taught StyleGAN to produce *attractive headshots*. Detail
that violates that prior gets discarded.

**The good news:** every edit you apply to $w^*$ stays on the natural manifold too, so the
edits look realistic. If you instead projected into W+ (one $w$ per layer, 9 216 free
parameters), reconstruction would be near-perfect but the inverted code would live far outside
the natural $W$ distribution — and the GANSpace PCs computed *for* that distribution would
produce noticeably worse edits.

This is the **fidelity ↔ editability tradeoff**: the GANSpace paper picks editability; this
notebook follows that choice.

---

## 4. How to reproduce

```bash
# starting from /Users/owen/Downloads/projet19_ima with target.jpg in place
pip install torch torchvision matplotlib numpy click requests Pillow nbformat ipykernel
jupyter nbconvert --to notebook --execute --inplace ganspace_realimage.ipynb
```

End-to-end wall-clock on M-series MPS:

| Phase | Time |
|---|---:|
| Setup + load FFHQ pickle (cached) | ~3 s |
| Load VGG16 (cached) | ~2 s |
| W stats (10 000 samples) | ~0.5 s |
| **W projection (500 steps)** | **~150 s** |
| Reconstruction + PCA load | ~1 s |
| Generate the 6×7 + 10×3 edit grids (~70 images) | ~5 s |
| **Total** | **~2.5 min** |

---

## 5. Files

| File | Size | What it is |
|---|---:|---|
| `target.jpg` | — | Input photo (you supplied) |
| `ganspace_realimage.ipynb` | ~5 MB | Runnable notebook with cached outputs |
| `projected_w.npy` | ~2 KB | Saved $w^*$ (re-run edits without re-projecting) |
| `ganspace_stylegan2_pca.npz` | ~130 KB | Re-used unchanged from the synthetic-face notebook |
| `ganspace_realimage_explanation.md` | — | This document |

---

## 6. Where this fits in the project

This is the **practical** half of Phase 3: the synthetic-face notebook proves the algorithm
works; this notebook demonstrates it on a real photograph, which is the editing scenario any
realistic face-editing application has to support. Together with `ganspace.ipynb` (PGAN sanity
check) and `ganspace_stylegan2.ipynb` (canonical W-space implementation), the GANSpace half of
the project is now complete.

Phase 4 next steps:

- Run the **same `target.jpg`** through the InterFaceGAN smile/age/glasses directions and
  compare to the corresponding GANSpace edits on the same face. Build the side-by-side
  figure for the final report.
- Try **W+ projection** for comparison, just on this one image, to give the report a concrete
  example of the fidelity ↔ editability tradeoff.

---

## 7. References

> Härkönen, E., Hertzmann, A., Lehtinen, J., Paris, S.
> *GANSpace: Discovering Interpretable GAN Controls.* NeurIPS 2020.
> [arXiv:2004.02546](https://arxiv.org/abs/2004.02546)

> Karras, T., Aittala, M., Hellsten, J., Laine, S., Lehtinen, J., Aila, T.
> *Training Generative Adversarial Networks with Limited Data.* NeurIPS 2020.
> (provides the `projector.py` we adapted)
