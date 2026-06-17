# 🔬 Project 19 — Face Editing via Latent Code Manipulation

## General Information

| Field | Detail |
|---|---|
| **Supervisor** | Yann Gousseau |
| **Team** | Tong ZHENG · Yuang DING · Ke MA · Yongyan LUO |
| **Institution** | Télécom Paris |
| **Period** | May 5 — June 1, 2026 |
| **Status** | In progress — Week 1 / 4 |

---

## 🎯 Main Objective

To deeply understand the **StyleGAN** and **StyleGAN2** architectures, then implement **latent code manipulation** methods enabling **semantic face editing** — i.e., the controlled modification of visual attributes (age, smile, glasses…) by directly acting within the latent space of a generative model.

---

## 📌 Specific Goals

1. **Master StyleGAN / StyleGAN2** — understand the mapping network, the W latent space, style injection (AdaIN), artifact removal, and path length regularization.
2. **Implement InterfaceGAN** — semantic manipulation via trained separating hyperplanes in the W space, enabling continuous and controlled attribute editing.
3. **Implement GANSpace** — structuring the latent space through Principal Component Analysis (PCA), uncovering interpretable directions of variation.

---

## 🗓️ Work Plan — 4 Phases over 4 Weeks

### Phase 1 — Theoretical Understanding *(May 5–11)* 🟢 In progress
> Master the foundations of StyleGAN/StyleGAN2 and latent space manipulation methods before any implementation.
- Read **StyleGAN** — mapping network, W space, style injection
- Read **StyleGAN2** — artifact removal, path length regularization
- Read **InterfaceGAN** — manipulation via separating hyperplanes in W
- Read **GANSpace** — interpretable directions via PCA in W
- Read **AdaIN** — theoretical basis for style injection in StyleGAN
- Read **Progressive GAN** — architectural predecessor of StyleGAN

### Phase 2 — Setup & Implementation *(May 12–18)* ⚪ Upcoming
> Set up the working environment and produce first face generations from a pre-trained model.
- Install Python 3.8+, CUDA 11.x, PyTorch
- Clone **stylegan2-ada-pytorch** (NVLabs) and **stylegan2-pytorch** (rosinality)
- Download the pre-trained **FFHQ (1024×1024)** checkpoint
- Generate synthetic faces by sampling the latent space
- Explore the W space: interpolations, truncation trick, visualizations

### Phase 3 — Experimentation *(May 19–25)* ⚪ Upcoming
> Implement and test both semantic manipulation methods on target attributes.
- **InterfaceGAN**: direction vector manipulation in W
  - Attribute editing: **Age** (progressive aging / rejuvenation)
  - Attribute editing: **Smile** (continuous addition / removal)
  - Attribute editing: **Glasses** (presence / absence)
- **GANSpace**: PCA on a set of sampled W codes to discover interpretable directions

### Phase 4 — Analysis & Write-up *(May 26 – June 1)* ⚪ Upcoming
> Analyze and compare the results of both approaches, then write the final report.
- Compare **InterfaceGAN** vs **GANSpace** (quality, interpretability, generality)
- Prepare **visualizations**: image grids, interpolation curves
- Write the **final report**: introduction, methods, experiments, discussion, conclusion

---

## 🔑 One-sentence Summary

This project explores how to represent a face in StyleGAN's latent space and then modify it in a controlled, semantic manner using two complementary approaches — **InterfaceGAN** (supervised hyperplanes) and **GANSpace** (unsupervised PCA) — with the goal of comparing their effectiveness and interpretability on targeted visual attributes.
