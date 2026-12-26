# CIFAR-10 image classification

**The CNN recognized 927 more test images with about one eighth as many parameters.** Did every class benefit? I revisited our image classification project with a small, matched training run.

[Original algorithms](research/implementation.md) · [Class report](research/writeup.pdf) · [NumPy implementation](scratch.py) · [Comparison code](vision.py)

![Training class counts and held-out recall for a dense network and a CNN](results/classes.png)

The training batch contains roughly 1,000 examples per class. On the right, each point shows the fraction of the 1,000 test images of that class identified correctly. The CNN recognized 676 trucks versus 399 for the MLP. Cats went the other way, from 335 to 315. The CNN labeled 285 cats as dogs.

[MLP confusion matrix](results/mlp.csv) · [CNN confusion matrix](results/cnn.csv) · Rows follow the header order and represent true classes. Columns represent predictions.

## What changed between models?

| Model | Parameters | Test accuracy |
|---|---:|---:|
| Dense MLP | 197,322 | 42.80% |
| Two convolutional layers | 25,578 | 52.07% |

A dense layer learns separate weights for pixels at different locations. A convolution slides the same small filter across the image, so a learned edge detector can respond in several places. This helps explain the parameter savings.

Both PyTorch models trained on the first 10,000 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) training images for three epochs with Adam, seed 42 and the same shuffled batches. Channel scaling uses training data only. The test set contains all 10,000 official test images. One run cannot establish how much the advantage varies across seeds.

## Follow the gradients by hand

![Training loss for the NumPy network across three epochs](results/chart.svg)

[The NumPy MLP](scratch.py) implements the forward pass, stable log-softmax, backpropagation and mini-batch SGD. [The gradient test](tests/test_scratch.py) perturbs individual weights and compares the resulting loss changes to the analytical derivatives.

The [NumPy run](results/scratch.txt) reached 35.29%. Training loss rose from 1.72 to 1.81 in epoch three. It used global scaling and SGD, so comparing it with the [PyTorch MLP](results/metrics.txt) changes several factors at once.

In the original class report, the best MLP with leaky ReLU reached 43.28% and the CNN reached 60.95%. Those experiments used a different training schedule. The original [Colab notebook](research/notebooks/Miniproject2_Colab.ipynb) includes the Keras and ResNet experiments.

## Does handwritten backpropagation match PyTorch?

I copied the NumPy weights into a PyTorch MLP and replayed every mini-batch. Both networks saw the same 10,000 training images and the same 10,000 test images. They used the training set’s global mean and standard deviation, 64 ReLU units, mean cross entropy and SGD at 0.02 with batches of 128. This isolates the implementation from the earlier Adam experiment.

| Epoch | NumPy accuracy | PyTorch accuracy | Different labels | Test loss (both) |
|---|---:|---:|---:|---:|
| 1 | 31.98% | 31.98% | 0 | 2.0682 |
| 2 | 33.64% | 33.64% | 0 | 1.9148 |
| 3 | 35.29% | 35.29% | 0 | 2.0139 |

Both implementations agreed on every predicted label at each checkpoint. Accuracy rose in epoch three while cross entropy worsened. A model can get more labels right yet assign very low probabilities to some correct classes, which carries a large loss.

The script also checks first-batch gradients against autograd and repeats the run in double precision. The float64 runs agreed with each other, though epoch two differed from float32. This is one shared initialization and batch order, so it checks implementation agreement rather than generalization across seeds.

[Comparison code](compare.py) · [Both precision runs](results/comparison.csv)

## Reproduce with Python 3.12

Run from the project root on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
curl -fL https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o cifar.tar.gz
python scratch.py cifar.tar.gz
python compare.py cifar.tar.gz
python analyze.py cifar.tar.gz
```

## About this project

This is a revisit of a project I worked on at McGill University in COMP 551 with Maxim Boucher and Allison Mazurek. I implemented Task 2, the activation-function comparison, and helped test and debug the models.

The [original class write-up](research/writeup.pdf) and [submitted notebooks](research/notebooks/) are preserved as submitted. The Python scripts, tests and new figures are a later revisit. The installation steps above apply to those scripts. The notebooks retain their original paths and environment assumptions.
