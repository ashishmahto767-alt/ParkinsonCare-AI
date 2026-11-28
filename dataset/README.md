# Parkinsons voice dataset

Run `python dataset/download_dataset.py` from the project root to download
`parkinsons.data` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/174/parkinsons).

The dataset contains repeated voice recordings from 31 people. The `name`
column identifies recordings and is used only to keep each participant's
recordings together during evaluation; it is not used as a model feature.
The `status` column is the dataset label (0 or 1).

UCI lists this dataset under the Creative Commons Attribution 4.0 license.
Please retain this attribution when sharing the dataset:

> Little, M. (2007). Parkinsons [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C59C74

This small research dataset is for educational experimentation only. Model
results are not clinical evidence and must not be used to diagnose or treat
anyone.
