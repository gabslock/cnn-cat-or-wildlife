# Cat or Wildlife: CNN and Decision Tree Comparison with XAI

Group project for CA3 (Human Centric Deep Learning 2026, TU Dublin HCAIM).

## Project status

The project classifies animal faces as cat or wildlife. The black-box CNN uses 64 × 64 RGB inputs. The glass-box decision tree uses 20 features from RGB colour statistics, GLCM texture and local binary patterns.

Sections 3 to 6 and the conclusion are written. On the same 400 test images, the two-block CNN reached 94% accuracy and the depth-5 decision tree 72%. Sections 1, 2 and 7 still need work before submission.

| Notebook section | Status |
| --- | --- |
| 1. Introduction | In progress: rationale and dataset citation to be completed |
| 2. Dataset and pre-processing | Code complete, data bias analysis to be added |
| 3. Model development | Complete |
| 4. Model performance evaluation | Complete, with a checkpoint replay for the reported results |
| 5. Explainable AI | Written: Grad-CAM, decision paths and background edits on eight test images |
| 6. Discussion | Written, awaiting group review |
| 7. Student individual contribution | In progress: two of four entries added |
| 8. Summary and conclusion | Written, awaiting group review |

Handover notes: [Gabriel](docs/gabriel-handover.md) · [Member 2 to Member 3](docs/member-3-handover.md) · [Member 3 to Member 4](docs/member-4-handover.md)

## Repository contents

- [Shared notebook](CA3_cnn_cat_or_wildlife.ipynb) contains all sections, with code, saved results and figures.
- `dataset/class0-wildlife/` and `dataset/class1-cat/` contain 1,000 JPEGs per class. Class 0 is wildlife and class 1 is cat.
- [Split manifest](ca3_split_manifest.csv) gives the fixed 1,280 training, 320 validation and 400 test image IDs with labels and SHA-256 hashes.
- [Test predictions](ca3_test_predictions.csv) gives one row per test image, including the true class, both predicted classes and both models' scores.
- `models/` contains the selected [CNN weights](models/cnn_two_block.weights.h5) and [fitted decision tree](models/decision_tree.joblib) used for the test results.
- `xai-inputs/` contains the animal masks and the forest and room photos used for the background edits in Section 5. [Sources and licence](xai-inputs/README.md)

## Working from the results

Open the notebook with the repository root as the kernel's working directory. Restart the kernel and run all cells with `RUN_TRAINING = False`, the default in the setup cell. Section 4 verifies the fixed checkpoints against all 400 saved test predictions. Section 5 uses the same checkpoints for the explanations, and Section 6 uses the explanation results. The plots and scores for the reported benchmark are backed by the committed CSVs and checkpoints.

For fresh model-development experiments, set `RUN_TRAINING = True` in the setup cell. Section 3 saves each run's checkpoints in newly created `ca3_cnn_checkpoints_*` and `ca3_tree_checkpoints_*` directories. Sections 4–6 still reproduce the reported benchmark from the committed models.

The college environment used Python 3.10.13, TensorFlow 2.12.0 and scikit-learn 1.2.2. To reproduce the CPU setup verified on Linux with Python 3.11, create a virtual environment and select it as the notebook's kernel.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
```
