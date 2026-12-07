# Method and implementation decisions

The source article is Ping et al., IEEE Access 14 (2026), 80456–80468, DOI 10.1109/ACCESS.2026.3695466. Figure 1 and Sections III–IV define the architecture; Section V provides reported experiments; Section VI identifies OCR quality, label coverage, temporal shift and compute as limitations. No separate appendix appears in the supplied article.

| Article component | Toolkit implementation |
|---|---|
| Eqs. 1–2: scaled dot-product multihead attention | PyTorch multihead attention |
| Eq. 4: residual numerical MLP | Input projection followed by residual GELU MLP and layer norm; resolves the input/hidden dimension mismatch in the displayed equation |
| Eqs. 5–6: FinBERT/chunk pooling | Stateless hashed word/bigram features, learned projection and query pooling; 48-word windows, 24-word stride, up to 12 chunks; no pretrained text encoder |
| Eqs. 7–8: LayoutLMv2 and LDS | Named anchor bounding-box geometry, clean group/page templates and mean Euclidean distance, with global fallback; no pixel/OCR backbone |
| Eq. 9: modality self-attention | Three modality tokens with attention masks and residual connection |
| Eqs. 10–11: ordered cross-modal stages | Numerical query attends to chunk tokens, then fused query attends to page tokens. `pooled_cross=True` uses single pooled keys as in the paper; with one key the attention softmax is identically 1 |
| Eqs. 12–14: gate and classifier | Feature-wise sigmoid gate mixing attended state and direct projection, with optional explicit quality vector |
| Eq. 15: clean reference cosine distance | Per-modality training EMA, then exact training-only reference recomputation after epoch selection; unavailable references yield null |
| Eqs. 3, 16: contrastive alignment | Cross-entropy over matching fraud pair and clean negatives, including the positive in denominator (standard InfoNCE, unlike the printed Eq. 3); missing pairs skipped |
| Eq. 17: evidence chain | Numeric mean-replacement score deltas (not SHAP), ranked text chunks, ranked layout pages and anchor distances |
| Eqs. 18–20: objective | Weighted BCE + alignment + normalized cross-covariance squared penalty over available pairs; normalization controls scale and batch size |

Differences: train-only global numeric scaling rather than same-year industry normalization, historical group/page clean templates rather than contemporaneous year templates, no SMOTE (avoids cross-modal interpolation of unrelated source documents), AdamW, small default hidden dimension 32 and four heads. Page selection uses LDS times quality; missing pages are masked. With no layout template, LDS is zero in model input, template coverage is separately encoded, and evidence reports null rather than claiming zero deviation. Group fallback does not use future records.

No-LDS ablation removes the score and LDS page ordering; other geometry remains. No-CMA replaces the entire attended/gated path with concatenation. No-quality disables quality scaling in fusion and modality dropout together; page preprocessing still uses quality, so it is a partial ablation. No-align and no-orth set the corresponding loss weights to zero. No-align retains diagnostic outputs, which is distinct from removing the complete evidence module. No claim is made that these match the paper's full ablation protocol.

The paper reports AUC-ROC 0.923 ± 0.004, F1 0.847 ± 0.007 and AP 0.842 ± 0.006 in Table 1. These are published numbers, not results of this toolkit. The supplied text also differs in its description of frozen versus fine-tuned FinBERT (Sections IV-F and V-D), and some plotted values differ from Table 1; no attempt is made to reconstruct those experiments without the original assets. The software results are kept exclusively in benchmark/results.
