# Handover: CA3 Cat or Wildlife (written by Gabriel for AI agents / teammates)

## Project
- TU Dublin HCAIM, Human Centric Deep Learning 2026, CA3 (50% weighting, group work). Brief: `CA3-2026.pdf`.
- Goal: binary image classification (cat vs wildlife) with two models, **CNN (black box)** and **Decision Tree (glass box)**, then apply **XAI** to both and compare.
- Deliverable: one Jupyter notebook, `CA3-cnn-cat-or-wildlife.ipynb`, submitted as `.ipynb` and HTML/PDF.
- Team: Gabriel Jucá Menezes de Mendonça (A00046913), Ian Sullivan (A00049616), Juraj Madzunkov (X00125772), Shivashankar Nagarajan (A00047093).
- Dataset: Animal Faces (cat, dog, wildlife at 512x512). Only the cat and wildlife classes are used.

## Gabriel's status
My part (sections 1-2: introduction, dataset exploration and pre-processing for both models) is **partially done**. The code is written and runs. I still need to finish the written part and bring each section to its word count (about 400 words each). The bias investigation in 2.1 also still needs expanding.

## Done so far (notebook state)
Sections 1-2 coding is complete. Still need work on word count. Sections 3.1 and 3.2 hold placeholder models only. Sections 4-8 are empty headings.

1. **Header, AI declaration (draft), Introduction.** The introduction is brief and could be expanded to a proper rationale of about 400 words.
2. **Imports.** TensorFlow/Keras, sklearn, skimage, PIL, matplotlib. A GPU memory cap of 750 MB is set for the shared data science server.
3. **2.1 Exploration.** `dataset/class0-wildlife` and `dataset/class1-cat` each hold 1000 images, randomly sampled from the full set. The classes are balanced and there are 2000 images in total. The notebook displays 5 sample images per class. The `.ipynb_checkpoints` folder is removed from `dataset/`.
4. **2.2 CNN pre-processing.**
   - Seed 1, images resized to 64x64, RGB, batch size 32.
   - `ImageDataGenerator` with `validation_split=0.2`. The train generator uses rescale 1/255, rotation 10, zoom 0.1, shifts 0.1 and horizontal flip. The validation generator only rescales.
   - Result: 1600 training and 400 validation images. Labels are `{'class0-wildlife': 0, 'class1-cat': 1}`.
   - Variables: `train_batch_processing`, `valid_batch_processing`.
5. **2.3 Decision tree pre-processing.**
   - Images are loaded as uint8 64x64 RGB into `X_raw` and `y`.
   - Stratified 80/20 split with seed 1 gives `X_train_raw`, `X_test_raw`, `y_train`, `y_test`.
   - `extract_features()` builds 16 GLCM texture features per image, following Loddo and Di Ruberto (2021, https://doi.org/10.3390/jimaging7090171). The image is converted to grayscale with `cv2`, and `graycomatrix` uses distance 1, 256 levels, symmetric and normed. Four properties (contrast, homogeneity, energy, correlation) are taken at four angles (0°, 45°, 90°, 135°).
   - The previous 35 features (RGB histograms, Sobel edge count, LBP) were replaced. The LBP warning is gone.
   - Outputs are `X_train_feats` (1600x16), `X_test_feats` (400x16) and `feature_names` (e.g. `Contrast 0°`), plus an example feature printout for one image per class.
   - New imports: `cv2`, `graycomatrix`, `graycoprops`.
6. **3.1 and 3.2 placeholders** (explicitly marked "can be deleted"):
   - CNN: one Conv2D(32), MaxPool, Dense(128) and a 2-unit softmax. It was trained for 5 epochs and reached about 0.91 validation accuracy (last run; results vary between runs). The loss is `sparse_categorical_crossentropy`.
   - Decision tree: `DecisionTreeClassifier(max_depth=20)` reached about **0.675** test accuracy on the 16 GLCM features (same as with the old 35 features).

## Caveats and notes
- The CNN's validation set is the Keras generator split. The decision tree's test set comes from sklearn `train_test_split`. These are **different splits** of the same data, so the two models are not evaluated on identical images. For a fair comparison and for XAI on specific images, use one shared split. Options are to build the CNN arrays from `X_train_raw`/`X_test_raw`, or to use `shuffle=False` generators and map filenames to the tree features.
- With a 2-unit softmax and `class_mode='binary'`, labels are 0/1 scalars, which works with sparse categorical loss. A 1-unit sigmoid with binary crossentropy would be simpler.
- `dataset/` is committed in the repo, and `docs/` exists (check its contents).
- The notebook was run on a conda Python 3.10 server with an NVIDIA A40.

## What comes next (TODO)
1. **Model development (3, about 500 words).**
   - Replace the placeholders with tuned models.
   - CNN: deeper Conv/Pool blocks, dropout and batch normalisation, early stopping, and a comparison of at least 2-3 variants.
   - Decision tree: tune `max_depth`, `min_samples_leaf` and `criterion` with GridSearchCV or cross-validation, and consider pruning for interpretability.
   - Write the rationale for choosing each model and the order of development.
2. **Evaluation (4, about 1000 words).**
   - Compare the models on the same test images: accuracy, precision, recall, F1, confusion matrices, ROC/AUC and training curves.
   - Discuss overfitting, and compare cost and interpretability trade-offs.
3. **XAI (5, about 1000 words, 25 marks).**
   - Glass box: plot the tree (`plot_tree`), print the rules, show feature importances and trace decision paths for specific predictions.
   - Black box: Grad-CAM, plus LIME and/or SHAP.
   - Use at least 2 correct and 2 incorrect predictions per model, with the same images shown for both models where possible.
4. **Discussion (6, about 1000 words, 20 marks).** Relate the XAI results to correct and incorrect predictions, for example whether the CNN focuses on faces or on backgrounds, and which texture features (GLCM contrast, homogeneity, energy, correlation) the tree relies on. Note the features no longer include colour, so colour-based explanations do not apply. Compare the two models and discuss the risks of bias.
5. **Summary and conclusion (8).** Relate the findings back to glass box versus black box.
6. **Section 7, individual contributions.** List each member's work. Each student also uploads a separate document of at most 500 words.
7. **Finalise.**
   - Fill in and sign the AI declaration.
   - Expand the introduction and the bias analysis.
   - Check the total word count is 3000-4500.
   - Restart the kernel and run all cells.
   - Export the HTML/PDF and keep the `.ipynb`.
   - Prepare the 20-minute presentation (5 minutes each).
