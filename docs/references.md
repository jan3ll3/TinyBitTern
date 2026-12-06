# References

TinyBitTern builds on the following work. Bibliographic details were checked against arXiv on 2026-12-05.

| Element in TinyBitTern | Origin |
|---|---|
| Ternary absmean weights, per-token absmax activations, latent weights with STE, RMSNorm before each quantised linear | BitNet b1.58 [2], building on BitNet [1]; STE [9] |
| Gated squared-ReLU FFN | BitNet b1.58 2B4T [3] |
| 4-bit activations, A8 → A4 two-stage training | BitNet a4.8 [4], BitNet v2 [5] |
| Hadamard rotation before 4-bit activation quantisation (o and down sites) | BitNet v2 [5]; rotations for 4-bit inference: QuaRot [14] |
| Stochastic rounding of low-precision values | Gupta et al. [6] |
| Block-wise quantised optimizer states | Dettmers et al. [7] |
| Zero-free linear map for the 4-bit second moment | Li, Chen, Zhu [8] |
| Low-precision weights updated directly with stochastic rounding (closest published analogue of the 8-bit latent codes) | DQT [11] |
| One second moment per row (simulation option) | Adam-mini [12] |
| Error feedback into momentum (simulation option) | ECO [13] |
| Block recomputation | Chen et al. [10] |
| AdamW, RoPE, RMSNorm | [15], [16], [17] |

What the codebase itself contributes is engineering: the combination of 8-bit stochastically rounded latent
codes, 4-bit moments, exact 4-bit activation storage for backward and per-layer updates inside backward in one
trainer; the mid-rise latent grid aligned with the ternary threshold and its drift-triggered rebuild; the exact
two-pass global-norm clip; the fused Triton update kernel. No literature search has established that these
details are new, and TinyBitTern does not introduce a new architecture or learning rule.

1. H. Wang, S. Ma, L. Dong, et al. "BitNet: Scaling 1-bit Transformers for Large Language Models." arXiv:2310.11453, 2023. https://arxiv.org/abs/2310.11453
2. S. Ma, H. Wang, L. Ma, et al. "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits." arXiv:2402.17764, 2024. https://arxiv.org/abs/2402.17764
3. S. Ma, H. Wang, S. Huang, et al. "BitNet b1.58 2B4T Technical Report." arXiv:2504.12285, 2025. https://arxiv.org/abs/2504.12285
4. H. Wang, S. Ma, F. Wei. "BitNet a4.8: 4-bit Activations for 1-bit LLMs." arXiv:2411.04965, 2024. https://arxiv.org/abs/2411.04965
5. H. Wang, S. Ma, F. Wei. "BitNet v2: Native 4-bit Activations with Hadamard Transformation for 1-bit LLMs." arXiv:2504.18415, 2025. https://arxiv.org/abs/2504.18415
6. S. Gupta, A. Agrawal, K. Gopalakrishnan, P. Narayanan. "Deep Learning with Limited Numerical Precision." ICML 2015. arXiv:1502.02551. https://arxiv.org/abs/1502.02551
7. T. Dettmers, M. Lewis, S. Shleifer, L. Zettlemoyer. "8-bit Optimizers via Block-wise Quantization." ICLR 2022. arXiv:2110.02861. https://arxiv.org/abs/2110.02861
8. B. Li, J. Chen, J. Zhu. "Memory Efficient Optimizers with 4-bit States." NeurIPS 2023. arXiv:2309.01507. https://arxiv.org/abs/2309.01507
9. Y. Bengio, N. Léonard, A. Courville. "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation." arXiv:1308.3432, 2013. https://arxiv.org/abs/1308.3432
10. T. Chen, B. Xu, C. Zhang, C. Guestrin. "Training Deep Nets with Sublinear Memory Cost." arXiv:1604.06174, 2016. https://arxiv.org/abs/1604.06174
11. K. Zhao, T. Tabaru, K. Kobayashi, et al. "Direct Quantized Training of Language Models with Stochastic Rounding." ACML 2025 (PMLR 304). arXiv:2412.04787. https://arxiv.org/abs/2412.04787
12. Y. Zhang, C. Chen, Z. Li, et al. "Adam-mini: Use Fewer Learning Rates To Gain More." ICLR 2025. arXiv:2406.16793. https://arxiv.org/abs/2406.16793
13. M. Nikdan, A. Zandieh, D. Alistarh, V. Mirrokni. "ECO: Quantized Training without Full-Precision Master Weights." arXiv:2601.22101, 2026. https://arxiv.org/abs/2601.22101
14. S. Ashkboos, A. Mohtashami, M. L. Croci, et al. "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs." NeurIPS 2024. arXiv:2404.00456. https://arxiv.org/abs/2404.00456
15. I. Loshchilov, F. Hutter. "Decoupled Weight Decay Regularization." ICLR 2019. arXiv:1711.05101. https://arxiv.org/abs/1711.05101
16. J. Su, Y. Lu, S. Pan, et al. "RoFormer: Enhanced Transformer with Rotary Position Embedding." Neurocomputing 568:127063, 2024. arXiv:2104.09864. https://arxiv.org/abs/2104.09864
17. B. Zhang, R. Sennrich. "Root Mean Square Layer Normalization." NeurIPS 2019. arXiv:1910.07467. https://arxiv.org/abs/1910.07467
