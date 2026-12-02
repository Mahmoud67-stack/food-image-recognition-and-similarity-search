# Food Image Recognition and Similarity Search

Train a food-category classifier on frozen ImageNet MobileNetV3-Small features and
retrieve visually similar examples using exact cosine search over training embeddings.
Augmented training views fit a linear head. Clean training views form the retrieval
gallery, and held-out Food-101 images provide evaluation queries.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m unittest -v
python food.py train --data food-data --output food-run
python food.py predict --model food-run/food.pt --image YOUR_IMAGE.jpg --k 5
```

Training downloads the official [Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)
with Torchvision. The compressed archive is about 5 GB. The two sample-limit flags
bound the images used for training and evaluation. Set either limit to zero for its
full split. The classifier reports test accuracy and frequent confusion pairs.
Retrieval reports same-category hit rate at five for at most 100 held-out queries.
The prediction command prints relative gallery paths, labels and cosine similarities.

The repository includes source and synthetic tensor tests. Downloaded images and
model weights remain local. The tests verify model and retrieval behavior and do not
measure Food-101 accuracy.
