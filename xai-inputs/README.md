# Input assets for the Section 5 perturbation experiments

These files are experiment inputs, not classifier training or test data. The notebook reads the original animal images from `dataset/` and builds the composites from the donor photos and reviewed alpha masks below. White in a mask preserves the original animal, black selects the donor, and intermediate values feather the boundary.

| File | Source |
|---|---|
| `forest.jpg` | [Unsplash forest photo](https://images.unsplash.com/photo-1441974231531-c6227db76b6e?w=900&fit=max&auto=format&q=85) |
| `room.jpg` | [Unsplash living-room photo](https://images.unsplash.com/photo-1600210492486-724fe5c67fb0?w=900&fit=max&auto=format&q=85) |

The donor photos are distributed under the [Unsplash License](https://unsplash.com/license). Record the photo-page credits in the final references once verified. The masks were reviewed before scoring; C2 used a hand contour refined with GrabCut, C3 and C4 used conservative hand traces, and the remaining five used IS-Net foreground segmentation with faint spill trimmed. The notebook does not need the segmentation model to replay the approved edits.

| Mask | Original image ID |
|---|---|
| `W1.png` | `dataset/class0-wildlife/flickr_wild_001693.jpg` |
| `W2.png` | `dataset/class0-wildlife/pixabay_wild_000239.jpg` |
| `W3.png` | `dataset/class0-wildlife/flickr_wild_003491.jpg` |
| `W4.png` | `dataset/class0-wildlife/pixabay_wild_000371.jpg` |
| `C1.png` | `dataset/class1-cat/pixabay_cat_001290.jpg` |
| `C2.png` | `dataset/class1-cat/pixabay_cat_004314.jpg` |
| `C3.png` | `dataset/class1-cat/pixabay_cat_004757.jpg` |
| `C4.png` | `dataset/class1-cat/pixabay_cat_002390.jpg` |
