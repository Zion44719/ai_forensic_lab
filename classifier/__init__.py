"""
Learned-classifier module.

This package is shipped as a *trainable scaffold*, not a pretrained
detector. See README.md in this directory for exactly what that means
and why -- short version: real deepfake classifiers are trained on
gated academic datasets (FaceForensics++, DFDC, Celeb-DF) that require
individual registration and license agreement with the dataset owners,
and this sandbox has neither those credentials nor general internet
access to fetch someone else's pretrained weights. The architecture,
data loaders, and training loop here are real and will produce a real
model once pointed at a real copy of the data.
"""
