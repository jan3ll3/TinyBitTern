# References

TinyBitTern builds on the following work. Bibliographic details were checked against arXiv on 2026-12-05 ([18] to [27] on 2026-12-09, after a prior-work search).

| Element in TinyBitTern | Origin |
|---|---|
| Ternary absmean weights, per-token absmax activations, latent weights with STE, RMSNorm before each quantised linear | BitNet b1.58 [2], building on BitNet [1]; STE [9] |
| Gated squared-ReLU FFN | BitNet b1.58 2B4T [3] |
| 4-bit activations, A8 → A4 two-stage training | BitNet a4.8 [4], BitNet v2 [5] |
| Hadamard rotation before 4-bit activation quantisation (o and down sites) | BitNet v2 [5]; rotations for 4-bit inference: QuaRot [14] |
| Stochastic rounding of low-precision values | Gupta et al. [6] |
| Block-wise quantised optimizer states | Dettmers et al. [7] |
| Zero-free linear map for the 4-bit second moment | Li, Chen, Zhu [8] |
| Ternary forward weights kept as 8-bit integers during training and updated with stochastic rounding | WAGE [20]; ternary training without any full-precision copy: GXNOR-Net [21]; low-precision language-model weights updated with stochastic rounding: DQT [11] |
| Low-precision weights with stochastic rounding, low-bit optimizer state and updates inside backward in one trainer on a 16 GB card (INT8, not ternary, weights) | Q-GaLore [22] |
| The forward pass's quantised activations kept for backward instead of a separate copy | at FP8: COAT [23]; in binary networks: Wang et al. [24]; separately compressed copies: ActNN [25] |
| One second moment per row (simulation option) | Adam-mini [12] |
| Error feedback into momentum (simulation option) | ECO [13] |
| Block recomputation | Chen et al. [10] |
| Parameter update inside backward, so no full set of gradients is held | LOMO [18]; PyTorch's optimizer-in-backward pattern [19] |
| Global-norm clipping with two backward passes (the first measures the norm, the second updates) | LOMO [18] |
| Clipping inside backward with a previous step's norm (the lagged clip) | Unsloth [26] uses the previous step's norm; TinyBitTern uses the largest of the last three |
| Fused low-bit optimizer kernels | bitsandbytes [7]; torchao [27] |
| AdamW, RoPE, RMSNorm | [15], [16], [17] |

What the codebase itself contributes is engineering: the combination of 8-bit stochastically rounded latent
codes, 4-bit moments, reuse of the forward's 4-bit activation codes in backward (each layer's float input is still kept, by
reference) and per-layer updates inside backward in one
trainer; the mid-rise latent grid aligned with the ternary threshold and its drift-triggered rebuild; the fused
Triton update kernel. Updating inside backward and the two-pass clip are prior work [18, 19], applied here to
packed low-bit state. Computing the output head and cross-entropy in chunks is a common technique and is not
claimed. A prior-work search on 2026-12-09 found earlier work for most single elements: 8-bit integer latent weights with
stochastic rounding for ternary networks (WAGE [20]), reuse of the forward's quantised activations in backward
(COAT [23], at FP8), a lagged clip inside backward (Unsloth [26]) and a combined low-memory trainer on a 16 GB card
(Q-GaLore [22], INT8 weights). It found no earlier trainer that combines them for ternary weights with 4-bit
activations, and no earlier use of a latent grid aligned with the ternary threshold; that is not a claim that
none exists. TinyBitTern does not introduce a new architecture or learning rule.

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
18. K. Lv, Y. Yang, T. Liu, Q. Gao, Q. Guo, X. Qiu. "Full Parameter Fine-tuning for Large Language Models with Limited Resources." ACL 2024. arXiv:2306.09782. https://arxiv.org/abs/2306.09782 (update inside backward: section 3.2; two-pass gradient norm: section 3.3.1)
19. PyTorch tutorials. "How to save memory by fusing the optimizer step into the backward pass." Created 2 October 2023; uses `Tensor.register_post_accumulate_grad_hook`, added in PyTorch 2.1. https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html
20. S. Wu, G. Li, F. Chen, L. Shi. "Training and Inference with Integers in Deep Neural Networks." ICLR 2018. arXiv:1802.04680. https://arxiv.org/abs/1802.04680
21. L. Deng, P. Jiao, J. Pei, Z. Wu, G. Li. "GXNOR-Net: Training deep neural networks with ternary weights and activations without full-precision memory under a unified discretization framework." Neural Networks 100, 2018. arXiv:1705.09283. https://arxiv.org/abs/1705.09283
22. Z. Zhang, A. Jaiswal, L. Yin, et al. "Q-GaLore: Quantized GaLore with INT4 Projection and Layer-Adaptive Low-Rank Gradients." arXiv:2407.08296, 2024. https://arxiv.org/abs/2407.08296
23. H. Xi, H. Cai, L. Zhu, et al. "COAT: Compressing Optimizer States and Activation for Memory-Efficient FP8 Training." ICLR 2025. arXiv:2410.19313. https://arxiv.org/abs/2410.19313
24. E. Wang, J. J. Davis, et al. "Enabling Binary Neural Network Training on the Edge." arXiv:2102.04270. https://arxiv.org/abs/2102.04270
25. J. Chen, L. Zheng, Z. Yao, et al. "ActNN: Reducing Training Memory Footprint via 2-Bit Activation Compressed Training." ICML 2021. arXiv:2104.14129. https://arxiv.org/abs/2104.14129
26. Unsloth pull request #20102, "Auto-fit full finetuning: clip by the global gradient norm inside backward", merged 2026-11-28. https://github.com/unslothai/unsloth/pull/20102
27. PyTorch torchao low-bit optimizers (AdamW8bit, AdamW4bit, AdamWFp8). https://github.com/pytorch/ao/tree/main/torchao/optim
