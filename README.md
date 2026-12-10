# Cat or Wildlife: CNN and Decision Tree Comparison with XAI

Group project for CA3 (Human Centric Deep Learning 2026, TU Dublin HCAIM).

## Summary
The project classifies animal face images as **cat** or **wildlife** using two models:
- **CNN** (black box), built with TensorFlow/Keras.
- **Decision tree** (glass box), trained on 16 hand-crafted GLCM texture features (contrast, homogeneity, energy and correlation at four angles).

Both models are compared, then explained with XAI techniques. The data comes from the Animal Faces dataset, using 1000 cat and 1000 wildlife images (resized to 64x64).

The full work is in `CA3-cnn-cat-or-wildlife.ipynb`. It is still in progress: see `docs/gabriel-handover.md` for the current state and next steps.

## Repository contents
- `CA3-cnn-cat-or-wildlife.ipynb`: the notebook.
- `dataset/class0-wildlife/` and `dataset/class1-cat/`: the images (1000 each).
- `docs/`: handover notes.

## How to run
The notebook is set up for the school **data science server**.

1. Upload `CA3-cnn-cat-or-wildlife.ipynb` and the whole `dataset/` folder to the **same directory** on the data science server. The notebook reads images from the relative path `dataset/`, so both must sit side by side.
2. Make sure `dataset/` contains only the two class folders (`class0-wildlife`, `class1-cat`).
3. Open the notebook in JupyterLab and select a Python 3 kernel.
4. Run all cells from top to bottom.
