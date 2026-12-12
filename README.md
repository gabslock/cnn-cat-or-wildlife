# Cat or Wildlife: CNN and Decision Tree Comparison with XAI

Group project for CA3 (Human Centric Deep Learning 2026, TU Dublin HCAIM).

## Project status

The project classifies animal faces as cat or wildlife. The black-box CNN uses 64 × 64 RGB inputs. The glass-box decision tree uses 20 features from RGB colour statistics, GLCM texture and local binary patterns.

Sections 3 and 4 are complete. The selected two-block CNN and depth-5 decision tree were evaluated on the same 400 test images. Section 5 is the next stage. [Sections 3 and 4 results commit](https://github.com/gabslock/cnn-cat-or-wildlife/commit/dfc2b5592e0fa00bd08d78c4c74c415f2b61493b) · [Member 3 handover](docs/member-3-handover.md)

## Repository contents

- [Shared notebook](CA3-cnn-cat-or-wildlife.ipynb) contains the development and evaluation code, saved results and figures.
- `dataset/class0-wildlife/` and `dataset/class1-cat/` contain 1,000 JPEGs per class. Class 0 is wildlife and class 1 is cat.
- [Split manifest](ca3_split_manifest.csv) gives the fixed 1,280 training, 320 validation and 400 test image IDs with labels and SHA-256 hashes.
- [Test predictions](ca3_test_predictions.csv) gives one row per test image, including the true class, both predicted classes and both models' scores.
- `models/` contains the selected [CNN weights](models/cnn_two_block.weights.h5) and [fitted decision tree](models/decision_tree.joblib) used for the test results.

## Working from the results

Use the repository root as the kernel's working directory so the notebook can find `dataset/` and both CSVs, and Section 5 can load the checkpoints from `models/`. The verified college environment used Python 3.10.13, TensorFlow 2.12.0 and scikit-learn 1.2.2. The handover describes how to load the selected checkpoints. [Member 3 handover](docs/member-3-handover.md)
