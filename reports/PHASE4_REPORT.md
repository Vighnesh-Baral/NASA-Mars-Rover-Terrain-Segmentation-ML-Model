# Phase 4 report: final evaluation on the expert test sets
**Date:** 2026-12-14

**Model:** `best.pt` from Phase 3, epoch 36:
- SHA-256 `41b559b2…fcbcb37`, checked by the script before use
- config hash `247db3f3ffb2ffcb`
- validation mIoU 0.8276

**Labels:** [Doc] = the reference guide, Project 2. [P2] = protocol approved in Phase 2/3. [Observed] = measured. [Rec] = my addition.

**Scope:** steps 7 (evaluate) and 8 (sand errors) of the reference guide. Step 9 (the Gradio demo) is not part of this phase.

---
## 1. Headline results
Mean IoU over the four classes on the 322 expert-labelled Curiosity images. 95 % confidence intervals come from an image-level bootstrap [Rec].

| Test set | Model mIoU | 95 % CI | All-soil baseline [Doc] | All-bedrock baseline [P2] | Model pixel accuracy |
|---|---|---|---|---|---|
| **test_min3** (unanimous, ≥ 3 experts) | **0.8251** | 0.730–0.945 | 0.1284 | 0.0560 | 0.9865 |
| **test_min1** (unanimous, ≥ 1 expert) | **0.6839** | 0.655–0.722 | 0.1147 | 0.0772 | 0.9300 |

**IoU per class** (model):
| Test set | soil | bedrock | sand | big rock |
|---|---|---|---|---|
| test_min3 | 0.9877 (0.980–0.993) | 0.9445 (0.922–0.962) | **0.9742** (0.960–0.984) | 0.3942 (0.016–0.866) |
| test_min1 | 0.9220 (0.898–0.941) | 0.8171 (0.784–0.847) | **0.8674** (0.827–0.899) | 0.1291 (0.045–0.261) |

- **Versus the all-soil baseline [Doc]:** the model beats it by **+0.697** mIoU on test_min3 (CI 0.597–0.816) and **+0.569** on test_min1 (CI 0.538–0.610).
- **Versus the paper:** the reference quotes about 96.7 % pixel accuracy for DeepLabv3+ on Curiosity test images, without saying which agreement level. This model reaches 98.65 % on test_min3 and 93.00 % on test_min1, so a like-for-like comparison isn't possible. As the reference stresses, pixel accuracy is dominated by soil; IoU per class is the honest number.
- **Resume line** [Doc template], with both sets stated rather than the better one alone:
  > "reaching 0.83 mean IoU and 0.97 IoU on sand on unanimous expert labels (test_min3), and 0.68 / 0.87 on the broader test_min1 set, versus 0.13 / 0.11 for an all-soil baseline."

## 2. Protocol [Doc]/[P2], applied once
- **Data:** only `test_min3` and `test_min1` were downloaded, as [Doc] evaluates those two (`test_download.json`):
  - pinned revision `93dbb79d`
  - test_min3: 108,159,213 bytes, SHA-256 `696f850c…`
  - test_min1: 108,664,164 bytes, SHA-256 `a1ceb177…`
  - These sizes equal those recorded remotely in Phase 2. `test_min2` was not downloaded.
- **Preprocessing:** identical to training-time validation. The full 1024² grey frame is resized to 512² (bilinear), ImageNet-normalised with grey replicated to 3 channels, and the logits are upsampled bilinearly to the native 1024² label grid.
- **Scoring:** one confusion matrix per set, accumulated over all pixels, with 255 ignored. Rover and range masks are applied as in [Doc] `prepare()`; on these expert labels they removed 0 labelled pixels, so the labels already exclude both.
- **Label check:** every test label value is in {0, 1, 2, 3, 255}. 35 test_min3 images have no unanimous pixel and contribute nothing; all 322 test_min1 images have labels.
- **Hardware and precision:** local RTX 4050, batch 1, bf16 autocast, `inference_mode` [P2 §8.2]. 47 s for both sets.
- **Cross-check first** [P2, Phase 3 plan §8 step 5]:
  - `best.pt` reloaded strictly ("All keys matched successfully"). Phase 3's open item is closed.
  - Full validation scored locally in bf16: **0.827448**, against Kaggle's fp16 0.827559. The difference of −0.000111 is within the 0.002 tolerance, so no fp32 run was needed.
  - Same 969,557,859 labelled pixels.
- **One-shot evaluation:** the script refuses to run the test evaluation a second time. Nothing was tuned on the test results: the model, threshold-free argmax and protocol were all fixed before the test files were downloaded.

## 3. Confusion matrices (row = expert label, column = prediction, % of the row)
**test_min3:**
| truth \ pred | soil | bedrock | sand | big rock |
|---|---|---|---|---|
| soil (51.4 % of px) | **99.38** | 0.55 | 0.07 | 0.00 |
| bedrock (22.4 %) | 1.32 | **98.18** | 0.06 | 0.44 |
| sand (26.2 %) | 0.09 | 2.30 | **97.61** | 0.00 |
| big rock (0.07 %) | 1.43 | 0.00 | 0.00 | **98.57** |

**test_min1:**
| truth \ pred | soil | bedrock | sand | big rock |
|---|---|---|---|---|
| soil (45.9 %) | **94.46** | 4.93 | 0.58 | 0.03 |
| bedrock (30.9 %) | 3.14 | **94.27** | 0.80 | 1.79 |
| sand (23.1 %) | 0.51 | 10.59 | **88.72** | 0.17 |
| big rock (0.20 %) | 17.20 | 23.82 | 6.27 | **52.71** |

- **[Doc] expectation:** "sand mixes with soil, big rock with bedrock."
- **[Observed] sand:** sand mixes with **bedrock**, not soil: 10.6 % of test_min1 sand is predicted as bedrock and only 0.5 % as soil.
- **[Observed] big rock:** big rock does mix with bedrock (23.8 %) as expected, and also with soil (17.2 %).

## 4. Why test_min1 scores lower than test_min3 [Observed]
- **Nesting:** the two sets contain the same 322 images. test_min3's labelled pixels are an exact subset of test_min1's, with **0 conflicting labels**. test_min3 keeps 60.2 % of test_min1's 194.3 M labelled pixels (`min1_vs_min3_decomposition.json`).

| test_min1 pixels | Pixels | mIoU | Pixel acc. | Sand recall |
|---|---|---|---|---|
| also labelled in test_min3 | 117.0 M | 0.8251 | 0.9865 | 0.976 |
| labelled only in test_min1 | 77.3 M | 0.5674 | 0.8445 | 0.695 |

- **The whole gap comes from the pixels that fewer experts labelled.** Those are the regions where agreement is hardest, and the model is right on 84 % of them.
- **Reporting:** report both numbers. test_min3 measures performance where the ground truth is most certain; test_min1 measures it on harder, more ambiguous terrain.

## 5. Big rock: unstable, as the reference warns [Doc]
- **test_min3:** big rock appears in **5 of 322 images** (77,698 px, 0.07 %).
  - The model finds 98.6 % of it, but its precision is 0.40: false big rock on bedrock outweighs the tiny true area.
  - The CI is **0.016–0.866**. This one class makes the test_min3 mIoU interval wide; the other three classes are tight.
- **test_min1:** 53 images. Recall 0.53, precision 0.15, IoU 0.129 (CI 0.045–0.261).
- **On validation** it scored 0.53, so big rock is the model's weakest class everywhere (also the paper's weakest).
- **README wording:** describe big rock as unreliable rather than quoting a single number.

## 6. Sand errors [Doc step 8] (`sand_errors.json`, `sand_errors_<set>.csv`, `figures/sand_*.png`)
| | test_min3 | test_min1 |
|---|---|---|
| Images containing sand | 110 | 170 |
| Sand pixels missed | 0.73 M of 30.6 M (2.4 %) | 5.05 M of 44.8 M (11.3 %) |
| Missed sand predicted as bedrock / soil / big rock | **96.1 %** / 3.8 % / 0.2 % | **93.9 %** / 4.6 % / 1.5 % |
| False sand (other terrain called sand) | 0.06 M px | 1.02 M px |
| Images holding half of all missed sand | 8 | 18 |
| Median per-image sand recall | 0.996 | 0.664 |

**What the worst images have in common** [Observed: the 8 worst images per set, inspected in `figures/`]:
1. **Thin sand on and between bedrock.** The missed sand is a thin cover or drift lying in the gaps and fractures between flat bedrock plates, or a veneer over rock. The model labels the whole surface bedrock; in several images it finds no sand at all (recall 0).
   - In test_min3 these are small patches: on average 58 k sand pixels in the worst images vs 296 k in the others. Broad sand fields are found reliably.
2. **Concentrated in a few places.** The worst images cluster in a few site/sol locations: site 058 sol 1468, 049/1087, 057/1438 and 052/1204–1221. They are bedrock-dominated plains with sand pockets.
   - These sites are all in the training set (313 of 322 test images come from training sites, but none from the same sols; Phase 2 `test_image_overlap.json`). The miss is therefore not caused by unseen terrain types.
3. **Not brightness.** Mean image brightness is similar for the worst images and the rest (52–55 vs 55–56 grey levels).
   - Missed sand sits slightly lower in the frame than found sand (row centroid 0.55 vs 0.49, where 0 is the top): nearer the rover, where sand texture over rock is most visible but thin.
4. **Safety relevance [Doc]:** sand is the class that matters most for driving. On these scenes the error is conservative in type (sand called rock, not soil), but it is still a miss of soft ground.

**Also observed (unscored):** the model paints sand on the **sky** above the horizon and sand/big rock on **rover hardware** (wheels, deck).
- Those pixels are 255 in every label, so the model never learned them and they are correctly excluded from all metrics.
- They will show up in a demo overlay (step 9) unless the sky and rover are masked or the caveat is stated.

## 7. Test-set independence (from Phase 1/2, unchanged)
- **Never used for training:** the 322 test images also occur as *unlabelled* rows of the HF train split. All are in the exclusion manifest and none was trained or validated on.
- **Sites, not sols:** 313 of them come from sites that appear in training and 9 from validation sites; **none** shares a sol with training or validation. So the test set is unseen at image and sol level, but not at site level. The scores should be read as "new days at known places".
- **Untouched until now:** the test labels were first read in this phase, by the evaluation run itself, after the model was frozen.

## 8. Files
- **Code:** `src/evaluate_test.py`, `src/sand_errors.py` (new; nothing earlier was modified).
- **Results in `reports/phase4/`:**
  - `crosscheck_val_bf16.json`, `test_download.json`
  - `test_results_bf16.json` (all metrics and confusion matrices, model and both baselines)
  - `test_bootstrap_ci.json`
  - `test_min{1,3}_bf16_per_image_cm.npz`
  - `min1_vs_min3_decomposition.json`
  - `sand_errors*.{json,csv}`, `figures/sand_*.png`
  - `phase4.log`
- **Kept on F: only** (gitignored under `data/`): the test parquet files and the predicted masks (`data/phase4/*.npz`).

## 9. Next (awaiting your approval)
- **[Doc step 9] Gradio demo:** upload a rover image and see the terrain overlay with sand highlighted. [Rec] It should mask or grey out the sky and rover body, and state that the model was not trained on them (§6).
- **README:** the results section is updated with the numbers above. Your choice whether to also add one sand-error figure.
- **Not planned:** no retraining or tuning on these test results. That would invalidate them as a held-out measure.
