# Proposed Report Outline

*Latent Space Analysis and Real Image Editing with StyleGAN, GANSpace, and InterFaceGAN*

## Main Storyline

The report can be written as a progression from understanding StyleGAN, to discovering meaningful latent directions, to applying these directions on real images where inversion becomes the main difficulty.

| Part | Role in the story |
| --- | --- |
| StyleGAN | Foundation: a generator with a structured latent space. |
| GANSpace | Exploration: unsupervised directions discovered with PCA. |
| InterFaceGAN | Control: semantic attribute directions learned with boundaries. |
| Inversion | Practical challenge: editing real images requires good latent codes. |

## Important Requirements from the Teachers

- The report should be written in a professional manner, with precise comments on numerical experiments.
- The introduction must explain the scientific context of the project and explicitly connect it to topics addressed in class.
- A clean bibliography is required; citations should be formatted consistently and not added casually at the end.
- The first section must describe the use of generative AI during the project and report writing, even if the use was limited.
- The report should be around 5 to 15 pages, excluding appendices and bibliography.

## Suggested Title

- Exploring and Controlling the Latent Space of StyleGAN for Face Image Editing
- Alternative: Latent Space Analysis and Real Image Editing with StyleGAN, GANSpace, and InterFaceGAN

## 0. Use of Generative AI

**Possible subsections:**

  - 0.1 How AI was used during the project
  - 0.2 How AI was used for report writing
  - 0.3 Concrete examples and limitations
- This section must appear first.
- State clearly how generative AI was used: paper clarification, structure, English reformulation, or debugging suggestions.
- Also state what AI was not used for, for example not generating experimental results.

## 1. Introduction

**Possible subsections:**

  - 1.1 Scientific context: generative models and image synthesis
  - 1.2 Link with the course: GANs, representation learning, and image processing
  - 1.3 Project objective and report storyline
- Introduce GANs and StyleGAN in the context of image generation.
- Clearly explain why this project is related to the course topics, such as deep generative models, latent representations, and image manipulation.
- Present the central question: can we understand and control the latent space of a trained generator?
- Announce the project path: StyleGAN reproduction, GANSpace exploration, InterFaceGAN semantic editing, then real image inversion.

## 2. StyleGAN as the Common Foundation

**Possible subsections:**

  - 2.1 Key ideas of StyleGAN
  - 2.2 Why StyleGAN is suitable for latent editing
  - 2.3 What we reproduced and what we learned
- Briefly explain the ideas needed later: mapping network, intermediate latent space, style modulation, layer-wise control.
- Mention that the original StyleGAN paper was read as the basis of the project.
- Explain that the reproduction was mainly used to understand the generator and its latent representation, not as the main contribution.

## 3. GANSpace: Unsupervised Exploration of Latent Directions

**Possible subsections:**

  - 3.1 Principle: PCA in latent/style space
  - 3.2 Reproduction on generated images
  - 3.3 Application to personal images
  - 3.4 Main observations and limits
- Explain the intuition: PCA can reveal important directions of variation in the generator's latent or style space.
- Describe the reproduction and show a few representative directions instead of many similar examples.
- For experiments on personal images, explain that inversion quality strongly affects the editing result.
- Main conclusion: GANSpace is useful for discovery, but its directions can mix several attributes and are harder to control on real images.

## 4. InterFaceGAN: Semantic Attribute Editing

**Possible subsections:**

  - 4.1 Principle: semantic boundaries in latent space
  - 4.2 From-scratch reproduction pipeline
  - 4.3 Disentanglement experiments: glasses and age
  - 4.4 Main observations and limits
- Explain the intuition: semantic attributes can often be separated by linear boundaries in latent space.
- Describe the from-scratch reproduction: latent codes, attribute prediction or labels, boundary training, and image editing along the boundary normal.
- Use glasses and age as key examples for discussing both success and entanglement.
- Main conclusion: InterFaceGAN is more targeted than GANSpace, but attribute directions are still correlated with dataset biases and other visual factors.

## 5. Real Image Inversion and Editing

**Possible subsections:**

  - 5.1 Why inversion is necessary
  - 5.2 VGG-based optimization
  - 5.3 Encoder-based inversion: pSp and e4e
  - 5.4 Reconstruction fidelity versus editability
- Explain why inversion is necessary: real images must first be projected into StyleGAN's latent space.
- Compare the three tested inversion strategies: VGG-based optimization, pSp, and e4e.
- Discuss the trade-off between reconstruction fidelity and editability.
- Main conclusion: good real image editing depends not only on the editing direction, but also on where the inversion places the image in latent space.

## 6. Discussion

**Possible subsections:**

  - 6.1 What the experiments show about StyleGAN's latent space
  - 6.2 GANSpace versus InterFaceGAN
  - 6.3 Why generated images are easier than real images
  - 6.4 Practical difficulties during reproduction
- Organize this part by lessons learned rather than by experiments.
- Possible lesson 1: StyleGAN's latent space is structured but not perfectly interpretable.
- Possible lesson 2: GANSpace and InterFaceGAN are complementary: one discovers directions, the other targets predefined attributes.
- Possible lesson 3: real images are more difficult than generated images because inversion becomes a bottleneck.

## 7. Conclusion

**Possible subsections:**

  - 7.1 Summary of the project storyline
  - 7.2 Main takeaways
  - 7.3 Advice for future students
- Summarize the progression: StyleGAN foundation, GANSpace exploration, InterFaceGAN semantic control, and inversion for real images.
- End with a balanced message: latent space editing is powerful, but precise control requires handling entanglement and inversion carefully.
- In the advice subsection, recommend starting from a small number of clear experiments, treating inversion as central, comparing methods on the same images, and saving intermediate results.

## Bibliography to Include

- Karras et al., A Style-Based Generator Architecture for Generative Adversarial Networks.
- Harkonen et al., GANSpace: Discovering Interpretable GAN Controls.
- Shen et al., Interpreting the Latent Space of GANs for Semantic Face Editing.
- Abdal et al., Image2StyleGAN: How to Embed Images Into the StyleGAN Latent Space?
- Richardson et al., Encoding in Style: a StyleGAN Encoder for Image-to-Image Translation.
- Tov et al., Designing an Encoder for StyleGAN Image Manipulation.

## Suggested Page Allocation

- AI use: about 0.5 page.
- Introduction and StyleGAN background: about 2 pages.
- GANSpace: about 3 pages.
- InterFaceGAN: about 3 pages.
- Real image inversion about 3 pages.
- Discussion and conclusion: about 1 to 2 pages.
