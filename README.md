# People Clothing Segmentation

A U-Net, built and trained from scratch in TensorFlow, that labels every pixel of a photo as one of 59 clothing and body classes or background.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gautamp45/People-Clothing-Segmentation/blob/main/main.ipynb)

![Photo, true mask and predicted mask for three validation images](images/results.png)

*Validation images: a good result, an average one and a poor one. Colours are scaled separately for each mask, so compare the shapes rather than the colours.*

## Results

| Metric (200 validation images) | Value |
|---|---|
| Pixel accuracy | 81.2% |
| Cross-entropy loss | 0.746 |

Pixel accuracy counts background, which covers about 75% of the ten sample masks in the notebook, so 81% is a smaller gain than it sounds. The model usually finds the person, hair, skin and legs. It often leaves holes in dark or patterned clothes and sometimes labels people in the background.

**Known issue:** the notebook also prints a mean IoU of about 0.52. That number is not valid. Keras's `MeanIoU` expects class numbers, but it receives one-hot masks and probabilities, and a model that predicts nothing would score about 0.49. The fix is to use `OneHotMeanIoU` and train again.

## How it works

- **Data:** 1,000 photos with masks from the [People Clothing Segmentation](https://www.kaggle.com/datasets/rajkumarl/people-clothing-segmentation) dataset, split into 800 for training and 200 for validation, resized to 544 × 824
- **Augmentation:** random horizontal flips and small brightness changes
- **Model:** U-Net with three down and three up stages (64 to 512 filters), skip connections and dropout; 7.7 million parameters
- **Training:** 10 epochs, Adam, batch size 4, categorical cross-entropy, with learning-rate reduction and early stopping

## Run it

The easiest way is the Colab badge above, with a GPU runtime. The dataset (616 MB) downloads automatically. The saved run took roughly 5 to 8 minutes per epoch.

To run it locally, use Python 3.9 to 3.11 (the pinned TensorFlow version has no build for newer ones):

```bash
git clone https://github.com/gautamp45/People-Clothing-Segmentation.git
cd People-Clothing-Segmentation
pip install -r requirements.txt kagglehub notebook
jupyter notebook main.ipynb
```

## What I would do next

1. Fix the IoU metric and report it for each class.
2. Stop applying random augmentation to the validation images.
3. Start from a pretrained encoder, since 800 images is little data for 60 classes.
4. Use a loss that handles rare classes better, such as Dice or focal loss.
