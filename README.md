# Cat or Wildlife: CNN and Decision Tree Comparison with XAI

Group project for CA3 (Human Centric Deep Learning 2026, TU Dublin HCAIM).

## Project status

The project classifies animal faces as cat or wildlife. The black-box CNN uses 64 × 64 RGB inputs. The glass-box decision tree uses 20 features from RGB colour statistics, GLCM texture and local binary patterns.

The integrated notebook is ready for team review in [pull request #2](https://github.com/gabslock/cnn-cat-or-wildlife/pull/2) (`ca3-integration` into `dev`). It is not yet ready for submission. On the same 400 test images, the two-block CNN reached 94% accuracy and the depth-5 decision tree reached 72%. No further model development or retraining is planned.

| Notebook section | Owner | Status |
| --- | --- | --- |
| 1. Introduction | Member 1 | In progress: expand the rationale and correct the dataset citation |
| 2. Dataset and pre-processing | Member 1 | Code complete; strengthen bias analysis, align split description and meet the word limit |
| 3. Model development | Member 2 | Complete, ready for team review |
| 4. Model performance evaluation | Member 2 | Complete, with checkpoint replay for the reported results |
| 5. Explainable AI | Member 3 | Written: Grad-CAM, decision paths and background edits on eight test images; review pending |
| 6. Discussion | Member 4 | Written, review pending |
| 7. Student individual contribution | All members | Members 2 and 4 complete; Members 1 and 3 pending |
| 8. Summary and conclusion | Member 4 | Written, review pending |
| AI declaration | Member 4 (team coordination) | Finalisation pending |

## Remaining work

**Member 1 — Sections 1, 2 and 7**

- Expand the introduction, problem context and dataset selection rationale, within the 400-word Section 1 limit.
- Replace the Safe Links placeholder with the actual dataset citation.
- Strengthen the data bias analysis. Balanced class counts alone do not establish balanced wildlife species, backgrounds or other image characteristics.
- Align the preprocessing description with the final shared split: 1,280 training (64%), 320 validation (16%) and 400 test images (20%).
- Bring Section 2 within its 400-word limit.
- Add the individual contribution to Section 7.

**Member 2 — Sections 3, 4 and 7**

- Notebook sections and individual contribution complete. Address any concrete issues identified during team review; no model changes planned.

**Member 3 — Sections 5 and 7**

- Review the integrated XAI results and explanations.
- Add the individual contribution to Section 7.

**Member 4 — Sections 6 and 8**

- Review the integrated discussion and conclusion.
- Coordinate the final signed AI-use declaration in accordance with the lecturer's guidance and actual use.

## Final group checklist

- [ ] All four members review the integrated notebook and resolve outstanding section-specific issues.
- [ ] Confirm all four student details and individual contributions appear in the notebook.
- [ ] Complete a final end-to-end checkpoint replay using the documented environment and verify the outputs and explanations.
- [ ] Audit the notebook against the brief, rubric, section limits and overall 3,000–4,500-word range.
- [ ] Finalise the required signed AI-use declaration.
- [ ] Approve and merge the integration pull request after team review.
- [ ] Export the final notebook to HTML or PDF alongside the `.ipynb` file.
- [ ] Each student prepares a separate contribution document (maximum 500 words), prepares their presentation and Q&A, and uploads the required project files and their contribution document.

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
