# Member 3 handover

Use the shared notebook at the integrated `dev` revision to start Section 5. Sections 3 and 4 were completed in the results commit below. The notebook and both CSVs belong together. [Sections 3 and 4 results commit](https://github.com/gabslock/cnn-cat-or-wildlife/commit/dfc2b5592e0fa00bd08d78c4c74c415f2b61493b)

## Files and environment

Open [the shared notebook](../CA3-cnn-cat-or-wildlife.ipynb) from a checkout containing `dataset/`, the [split manifest](../ca3_split_manifest.csv) and the [test predictions](../ca3_test_predictions.csv). Set the kernel's working directory to that checkout root. The verified environment used **Python 3.10.13, TensorFlow 2.12.0 and scikit-learn 1.2.2**.

Member 2 will share `ca3_xai_models.zip` separately. Extract it at the project root so the checkpoints are available under `models/`. The group download link is still pending.

| File | SHA-256 |
| --- | --- |
| `ca3_xai_models.zip` | `f48914a11c3452ea6ccb21b1a66102346d139f18bb61210ef352513bf4b3c3b2` |
| `models/cnn_two_block.weights.h5` | `0ded68ff1351fb6ae7d99b8ebe8d885418c3c4e4869cb01634b49daf2869d7c1` |
| `models/decision_tree.joblib` | `e790126ed6c88d0f370dbde05f762a4dcace055147069e755cb4c096acadee85` |
| `ca3_split_manifest.csv` | `fecf221c3947652065ce2341597d86da1c111eb5d5ea1ec136358fcf2382d21b` |
| `ca3_test_predictions.csv` | `dfbe91c6472495acdf30b87f43737c6672e578050fa44e090f626a8a35037836` |

Both selected checkpoints were reloaded successfully. Use the architecture in the notebook's **# Train the two-block CNN** cell to build the CNN and load its weights. The tree artifact contains the fitted model, 20 ordered feature names and the class mapping. Load that verified file with joblib in the recorded scikit-learn environment.

## Finished evaluation

Both models used the same 400 test IDs, with 200 images per class. Class **0 is wildlife** and class **1 is cat**.

| Selected model | Test accuracy | Macro F1 | ROC AUC | Wildlife errors | Cat errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two-block CNN | 94.00% | 0.9400 | 0.9851 | 17 / 200 | 7 / 200 |
| Decision tree | 72.00% | 0.7190 | 0.7976 | 68 / 200 | 44 / 200 |

The predictions CSV links every test image ID to its true label, both predicted labels and each model's wildlife and cat scores. The matching image files are already tracked under `dataset/`.
