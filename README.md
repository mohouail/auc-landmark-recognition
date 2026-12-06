# AUC Campus Landmark Recognizer

Recognizes 7 AUC New Cairo campus landmarks from phone photos and stitches panoramas,
using only classical computer vision: Harris and SIFT keypoints, ratio-test matching,
RANSAC homographies, color histograms, PCA, KNN, SVM and an MLP.
CSCE 4603 (Fundamentals of Computer Vision) course project, Fall 2026.

Two recognition methods are compared:

- **Method A**: match SIFT keypoints between a photo and every training photo
  (ratio test, one-to-one matching, RANSAC), then a KNN vote (k = 3) on the number of good matches.
- **Method B**: one global feature per photo (HSV color histogram, or a 32×32 grayscale image
  reduced with PCA), classified with an SVM or an MLP.

## Setup

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

1. Put each photo loose in its landmark folder, `data/raw/<landmark>/`, with these exact
   folder names: `pepsi_gate`, `sports_gate`, `seoudi`, `sse`, `waterfall`, `library`,
   `admin_building`. Panorama photos go in `data/raw/<landmark>/pano/`.
2. Open `notebooks/demo.ipynb` and run all cells. It renames the photos, writes
   `data/labels.csv`, resizes them into `data/processed/`, runs both methods, and saves
   every table and figure to `results/`.

Photos taken on a date listed in `TEST_DATES` (`src/config.py`) form the test set; all
others are training photos. Distance and angle can be typed into `labels.csv` by hand;
re-running keeps them.

## Layout

```
data/raw/<landmark>/      original photos (renamed <landmark>_<date>_<NNN>.jpg)
data/processed/           1024 px copies used by the code
data/labels.csv           one row per photo: landmark, date, split, distance, angle, lighting
src/config.py             every setting: landmark names, thresholds, test dates, seed
src/organize.py           renaming and labels.csv
src/data.py               loading, resizing, train/test split
src/features.py           Harris, SIFT, repeatability, color histogram, tiny image, PCA
src/matching.py           ratio test, one-to-one matching, RANSAC, match figures
src/recognition.py        Method A (KNN on matches) and Method B (SVM, MLP)
src/panorama.py           panorama stitching with feathered blending
src/evaluate.py           accuracy, confusion matrices, results table
src/utils.py              showing and saving figures
notebooks/checkpoint.ipynb  steps 1–3 on the first photo set
notebooks/demo.ipynb        full pipeline and all results
results/                  saved figures and tables
```

## Dataset

[fill: link to the zipped dataset]

## Results

[fill: accuracy table from results/accuracy.csv, plus one or two figures]
