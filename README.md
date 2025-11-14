---
license: cc-by-nc-nd-4.0
---

This repo contains important large files for [PeptiVerse](https://huggingface.co/spaces/ChatterjeeLab/PeptiVerse), an interactive app for peptide property prediction. 

- `embeddings` folder contains processed huggingface datasets with peptideCLM embeddings. The `.csv` is the pre-processed data.
- `metrics` folder contains the model performance on the validation data
- `models` host all trained model weights
- `training_data` host all **raw data** to train the classifiers
- `functions` contains files to utilize the trained weights and classifiers
- `train` contains the script to train classifiers on the pre-processed embeddings, either through xgboost or MLPs.
- `scoring_function.py` contains a class that aggregates all trained classifiers for diverse downstream sampling applications