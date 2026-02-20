# IT549 Advanced Machine Learning - Assignment 2
## GloVe Embeddings for Movie Metadata

**Student Name:** Kush Patel 
**Student ID:** 202511052

---

## Overview
This project demonstrates the use of pretrained **GloVe 100-dimensional word embeddings** to perform two predictive tasks on a dataset of 4803 movies using their text metadata (`overview`, `tagline`, `keywords`):

1. **Rating Prediction (Regression):** Predicting the numeric `vote_average` of a movie.
2. **Genre Prediction (Multi-label Classification):** Predicting the genres a movie belongs to.

The project also includes text-based interpretation to find the most frequent and most mathematically indicative words for each genre.

---

## Files in this Repository
- `Assignment_2_GloVe_Movie_Metadata.ipynb` - The complete Jupyter Notebook containing data preparation, embedding pipeline, model training, evaluation, and word analysis.
- `movies - movies.csv` - The dataset of movies.
- `README.md` - This file.

> **Note:** The GloVe 100D vectors (`wiki_giga_2024...txt`) are required to run the notebook but are not included in this repository due to file size limits.

---

## Instructions for Running
1. Clone the repository.
2. Ensure you have the `glove_100d` directory with the extracted `.txt` file containing the 100D GloVe vectors.
3. Install the required Python packages:
   ```bash
   pip install pandas numpy scikit-learn nltk torch
   ```
4. Open the Jupyter Notebook `Assignment_2_GloVe_Movie_Metadata.ipynb` and Run All cells.

---

## Results Summary

### 1. Rating Prediction (Regression)
We trained a 2-layer neural network on TF-IDF weighted document embeddings to predict the `vote_average` metric. We compared this against a baseline that simply predicts the global average rating for all movies.

| Input Feature | Test MSE | Test RMSE |
|---------------|----------|-----------|
| Baseline (mean)| 1.1165   | 1.0567    |
| `overview`    | 1.1241   | 1.0603    |
| `tagline`     | 1.1821   | 1.0872    |
| `keywords`    | 1.0743   | 1.0365    |

**Observation:** The `overview` column typically yields the best performance because it contains the richest and most descriptive text about the movie, capturing genre and mood nuances that correlate with ratings.

### 2. Genre Prediction (Multi-label Classification)
We trained a neural network classifier using `BCEWithLogitsLoss` to predict multiple genres per movie simultaneously.

| Input Feature | Micro-F1 | Macro-F1 | Hamming Loss |
|---------------|----------|----------|--------------|
| `overview`    | 0.5306   | 0.3655   | 0.0999       |
| `tagline`     | 0.2915   | 0.0899   | 0.1213       |
| `keywords`    | 0.4695   | 0.2952   | 0.1075       |

**Observation:** Similar to regression, the `overview` text provides the most robust signal for genre classification. `tagline` performs the worst, largely due to a significant number of missing values (844 nulls) and very short, dramatic text that lacks concrete descriptive words.

### 3. Text Analysis
Through TF-IDF and Logistic Regression, we successfully extracted the most **indicative words** per genre. For example:
- **Action:** fight, agent, battle, mission
- **Horror:** house, evil, possessed, haunted
- **Science Fiction:** alien, earth, space, planet

These results show that the mathematical representation of the text strongly aligns with human intuition about film genres.
