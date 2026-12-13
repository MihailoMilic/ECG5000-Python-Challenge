# Report updates after the seed fix (PR #13)

The seed fix changed every MLP and CNN number. All results in `results/` were
regenerated with the current code on Dec 13. PCA numbers did not change, and
neither did the chosen configurations (PCA k=2; MLP [64, 32], latent 16;
CNN [16, 32], kernel 3, latent 8).

Every item below quotes the LaTeX source exactly. Search for the **Find**
text (Ctrl/Cmd+F in Overleaf), paste the **Replace** text over it, tick the box.
Items are in the order they appear in `main.tex`.

Delete this file once the report is updated.

---

## 1. Abstract

- [ ] Wrong recall (0.993 was the ROC-AUC)

  Find:
  ```latex
  PCA reaches an F2 score of 0.981 and recall of 0.993.
  ```
  Replace:
  ```latex
  PCA reaches an F2 score of 0.981 and recall of 0.988.
  ```

- [ ] Old F2 values and the typo "PCA-AE"

  Find:
  ```latex
  The MLP-AE and PCA-AE reach F2 scores of 0.979 and 0.978, respectively.
  ```
  Replace:
  ```latex
  The MLP-AE and CNN-AE reach F2 scores of 0.980 and 0.981, respectively.
  ```

## 2. Cross-validation and Training Hyperparameters

- [ ] "No configuration reached 300 epochs" is false (latest best epoch was 381)

  Find:
  ```latex
  During cross validation no model configuration reached 300 epochs before early stopping.
  ```
  Replace:
  ```latex
  During cross validation every configuration stopped early, well before the maximum of 500 epochs; the latest best epoch was 381.
  ```

## 3. PCA subsection

- [ ] Latent size 2 is now the highest-scoring MLP value, so this sentence is no longer true

  Find:
  ```latex
  This was considered in cross validation and it was found to not be the best value for this hyperparameter in this case.
  ```
  Replace:
  ```latex
  This was considered in cross validation. For the MLP-AE it was within noise of the other values, and for the CNN-AE it was clearly worse than the chosen value (PR-AUC 0.963 against 0.975).
  ```

## 4. MLP Autoencoder subsection

This paragraph has hard line breaks in the source, so the Find texts are short.

- [ ] Find: `0.973 and 0.980` → Replace: `0.975 and 0.982`

- [ ] Find: `(up to 0.011)` → Replace: `(up to 0.010)`

- [ ] Latent 16 is the most stable but no longer the highest

  Find:
  ```latex
  the highest and most stable value ($0.980 \pm 0.001$)
  ```
  Replace:
  ```latex
  the most stable value across seeds ($0.978 \pm 0.001$)
  ```

- [ ] Find: `against 0.024--0.026 for two layers` → Replace: `against 0.023--0.024 for two layers`

- [ ] Find: `(PR-AUC 0.968--0.971)` → Replace: `(PR-AUC 0.962--0.972)`

- [ ] Find: `changed nothing (0.977--0.978)` → Replace: `changed nothing (0.976--0.977)`

- [ ] Find:
  ```latex
  A third layer lowered PR-AUC to 0.974 and nearly doubled
  ```
  Replace:
  ```latex
  A third layer gave a PR-AUC of 0.976 and nearly doubled
  ```

## 5. CNN Autoencoder subsection

- [ ] Find: `$0.979 \pm 0.003$` → Replace: `$0.975 \pm 0.003$`

- [ ] More channels, a third layer and larger kernels now score slightly higher (0.979--0.981 against 0.975), within fold noise

  Find:
  ```latex
  Two layers gave the best result. More channels or a third layer did not improve it.
  ```
  Replace:
  ```latex
  Two layers were enough. More channels or a third layer changed PR-AUC by only about 0.004 (0.979 against 0.975), far below the variation between folds (about 0.04).
  ```

- [ ] Find: `Several configurations were equally good, so we kept` → Replace: `Several configurations were within noise of each other, so we kept`

## 6. Results, first paragraph

- [ ] The CNN is now 0.0001 ahead of PCA, so "performed slightly better" no longer holds

  Find:
  ```latex
  but in some initialization even performed slightly better than them, producing an F2 score of 0.981 compared to 0.979 and 0.978 respectively.
  ```
  Replace:
  ```latex
  with all three reaching practically the same F2 score: 0.981 for PCA, against 0.980 and 0.981 respectively.
  ```
  Then also delete the words `not only` earlier in the same sentence
  (`not only matches the performance` → `matches the performance`).

- [ ] PCA no longer has the best recall (PCA and MLP miss 22, the CNN misses 18)

  Find:
  ```latex
  , and shows the numbers behind PCA's edge in recollection.
  ```
  Replace:
  ```latex
  .
  ```

## 7. Table "Best Model Configurations and Performance"

The old Recall row held the ROC-AUC values. Bold marks the best value per row.

- [ ] Find these five rows:
  ```latex
  Threshold value      & 0.3070   & 0.0809    & 0.0684    \\
  \colrule
  F2                   & \textbf{0.9808} & 0.9794          & 0.9776 \\
  Precision            & 0.9522          & \textbf{0.9535} & 0.9491 \\
  Recall               & \textbf{0.9931} & 0.9930          & 0.9899 \\
  PR-AUC               & \textbf{0.9864} & 0.9826          & 0.9708 \\
  ```
  Replace:
  ```latex
  Threshold value      & 0.3070   & 0.0765    & 0.0646    \\
  \colrule
  F2                   & 0.9808          & 0.9799 & \textbf{0.9809} \\
  Precision            & \textbf{0.9522} & 0.9478 & 0.9445          \\
  Recall               & 0.9883          & 0.9883 & \textbf{0.9904} \\
  PR-AUC               & \textbf{0.9864} & 0.9792 & 0.9741          \\
  ROC-AUC              & \textbf{0.9931} & 0.9918 & 0.9909          \\
  ```
  The ROC-AUC row is new. The Evaluation Metrics section says ROC-AUC is
  reported, but the table had no row for it. Drop that line if you don't want it.

## 8. Table "Final Detection Results"

- [ ] Find:
  ```latex
  Flagged     & 93   & 1851        & 90   & 1847 & 99   & 1845 \\
  Not Flagged & 2534 & \textbf{22} & 2537 & 26   & 2528 & 28   \\
  ```
  Replace:
  ```latex
  Flagged     & 93   & 1851 & 102  & 1851 & 109  & 1855        \\
  Not Flagged & 2534 & 22   & 2525 & 22   & 2518 & \textbf{18} \\
  ```

## 9. Results, reproducibility paragraph

- [ ] Find the whole paragraph that starts with
  `One important thing to mention here is that the test results are not fully reproducible`
  and ends with `with PCA being the simplest of the considered approaches.`

  Replace:
  ```latex
  The test results are reproducible: the random seed is set immediately before each network is built, and repeated runs on the same machine produced identical results. All three models achieve practically the same performance, with PCA being the simplest of the considered approaches.
  ```

## 10. Original Class Analysis

- [ ] `For class 3, PVC heartbeats, MLP performs best` is still true (83 of 86
  against 82). No change.

- [ ] Class 5 is no longer identical across models (PCA flags 19 of 22, MLP and CNN flag 20)

  Find:
  ```latex
  Identical results over the three models for class 5 suggest
  ```
  Replace:
  ```latex
  Nearly identical results over the three models for class 5 (PCA flags 19 of 22, the autoencoders 20) suggest
  ```

## 11. Table "Class-wise Detection Performance by Model"

PCA rows stay as they are.

- [ ] Find the MLP rows:
  ```latex
  & 1 & 2627 & 90 & 2537 & 0.0343 / -- \\
  & 2 & 1590 & 1582 & 8 & -- / 0.9950 \\
  & 3 & 86 & 84 & 2 & -- / 0.9767 \\
  & 4 & 175 & 162 & 13 & -- / 0.9257 \\
  & 5 & 22 & 19 & 3 & -- / 0.8636 \\
  ```
  Replace:
  ```latex
  & 1 & 2627 & 102  & 2525 & 0.0388 / -- \\
  & 2 & 1590 & 1581 & 9    & -- / 0.9943 \\
  & 3 & 86   & 83   & 3    & -- / 0.9651 \\
  & 4 & 175  & 167  & 8    & -- / 0.9543 \\
  & 5 & 22   & 20   & 2    & -- / 0.9091 \\
  ```

- [ ] Find the CNN rows:
  ```latex
  & 1 & 2627 & 99 & 2528 & 0.0377 / -- \\
  & 2 & 1590 & 1585 & 5 & -- / 0.9969 \\
  & 3 & 86 & 82 & 4 & -- / 0.9535 \\
  & 4 & 175 & 159 & 16 & -- / 0.9086 \\
  & 5 & 22 & 19 & 3 & -- / 0.8636 \\
  ```
  Replace:
  ```latex
  & 1 & 2627 & 109  & 2518 & 0.0415 / -- \\
  & 2 & 1590 & 1587 & 3    & -- / 0.9981 \\
  & 3 & 86   & 82   & 4    & -- / 0.9535 \\
  & 4 & 175  & 166  & 9    & -- / 0.9486 \\
  & 5 & 22   & 20   & 2    & -- / 0.9091 \\
  ```

## 12. Limitations

- [ ] The CNN alternatives now differ by 0.004--0.005, slightly more than the
  seed spread (0.003) but far less than the fold spread (0.04)

  Find:
  ```latex
  the best architectures differed by less than the seed-to-seed variation
  ```
  Replace:
  ```latex
  the best architectures differed by far less than the variation between folds
  ```

## 13. Conclusion

- [ ] Find:
  ```latex
  PCA with only 2 principal components matched, and in our runs exceeded, the MLP-AE and CNN-AE.
  ```
  Replace:
  ```latex
  PCA with only 2 principal components matched the MLP-AE and CNN-AE.
  ```

- [ ] 93 of 2,627 is 3.5%, not 5.5% (wrong before the seed fix too)

  Find: `approximately 5.5$\%$ of normal heartbeats` → Replace: `approximately 3.5$\%$ of normal heartbeats`

## 14. Reproducibility section

- [ ] Replace everything between `\section{Reproducibility}` and
  `\section{Declaration on the Use of Generative AI}` with:

  ```latex
  All randomness is seeded. The PyTorch seed is set immediately before each network is built, so the initial weights of a model do not depend on which models were trained before it. The hyperparameter sweeps train every configuration with a fixed seed on a single CPU thread. The final evaluation uses PyTorch's default multi-threading; two complete runs on the same machine produced identical results. On a different machine, thread count or library version, floating-point rounding can differ slightly and shift the epoch at which early stopping ends, so small differences in the MLP-AE and CNN-AE scores are possible. PCA involves no random initialization or iterative training and is deterministic.
  ```

## 15. Figure in Appendix "Abnormal Heartbeat Reconstructions"

- [ ] Re-upload `results/test/11_abnormal_heartbeat_reconstructions.png` to
  Overleaf (same file name, so no source change). The MLP and CNN curves and
  MSE labels changed. The sentence `PCA consistently has the highest
  reconstruction error in all cases` is still true.

The other figures (`training_heartbeats.png`, `mean_heartbeats.png`,
`01_pca_cumulative_explained_variance.png`) did not change.

---

## Optional: typos spotted in the source

| Find | Replace |
|---|---|
| `beacuse` | `because` |
| `other training hyperparameters, like batch size` | `Other training hyperparameters, like batch size` |
| `This criteria suggests` | `These criteria suggest` |
| `explaination` | `explanation` |
| `has it's mean location` | `has its mean location` |
| `well preforming` | `well performing` |
| `allowinga for` | `allowing for` |

(`hese variations` disappears with item 14.)

---

## Where the numbers come from

| Report item | File |
|---|---|
| Best Model Configurations and Performance | `results/test/final_model_comparison.csv` |
| Final Detection Results | `results/test/final_classification_mtx.csv` |
| Class-wise Detection Performance | `results/test/final_per_class_comparison.csv` |
| Latent size numbers (items 3, 4, 5) | `results/validation/latent_sweep_summary.csv` |
| Architecture numbers (items 4, 5, 12) | `results/validation/architecture_sweep_summary.csv` |

To reproduce: `python final_evaluation.py`, then
`python hyperparameter_sweeps.py latent` and
`python hyperparameter_sweeps.py architecture`.
