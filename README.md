# Identifying Outlier Reviewers on TripAdvisor Using Anomaly Detection

## Project Overview
This project applies unsupervised anomaly detection to TripAdvisor user rating profiles to identify accounts whose rating behavior significantly deviates from the majority baseline (such as potential spammers, extreme-bias raters, or hyper-niche reviewers) without relying on labeled ground-truth data.

## Objectives
- Perform Exploratory Data Analysis (EDA) on multi-dimensional TripAdvisor user rating summaries.
- Standardize continuous rating features using `StandardScaler` for distance-based modeling.
- Implement and tune **Isolation Forest** and **DBSCAN** to flag anomalous reviewer profiles.
- Project the 4D rating space to 2D using **Principal Component Analysis (PCA)** to visualize outlier boundaries.
- Profile anomalous vs. normal user groups and provide actionable platform moderation recommendations.

## Dataset Description
The dataset (`dataset/original_dataset.csv`) contains **980 user records** and **5 columns** with zero missing values:
- `user_id`: Unique user identifier (`User 1` to `User 980`).
- `avg_museum_rating`: Average rating given to museum attractions.
- `avg_park_rating`: Average rating given to park and outdoor attractions.
- `avg_restaurant_rating`: Average rating given to restaurant and dining establishments.
- `avg_nightlife_rating`: Average rating given to nightlife and evening entertainment venues.

## Methodology
1. **Data Inspection & Sanitation**: Checked data types, missing values, and duplicates; isolated `user_id` from the 4 continuous features.
2. **EDA**: Analyzed feature distributions (histograms + KDE), univariate outliers (boxplots), and feature correlations (heatmap).
3. **Feature Scaling**: Applied Z-score standardization (`StandardScaler`) to ensure zero mean and unit variance.
4. **Isolation Forest**: Evaluated contamination levels (`0.01`, `0.03`, `0.05`) and fitted the primary model with `contamination=0.01` (`n_estimators=100`, `random_state=42`).
5. **DBSCAN**: Used a `k=8` nearest-neighbor distance graph to select `eps=1.1` with `min_samples=8`.
6. **PCA Visualization & Comparative Profiling**: Reduced the 4D scaled features to 2D (`PC1`, `PC2`) and compared statistical profiles and model overlap.

## Installation Instructions
```bash
git clone <repository-url>
cd 13IdentifyingOutlierReviewersonTripAdvisorUsingAnomalyDetection
pip install -r requirements.txt
jupyter notebook identifying_outlier_reviewers_tripadvisor.ipynb
```

## Actual Results
- **Isolation Forest (`contamination=0.01`)**: Flagged **10 extreme outliers (1.02%)** and **970 normal users**.
- **DBSCAN (`eps=1.1, min_samples=8`)**: Identified **1 main cluster** of **931 mainstream users (95.00%)** and **49 noise/outlier users (5.00%)**.
- **Cross-Model Consensus**: **10 out of 10 (100.0%)** of the top 1% Isolation Forest outliers were also independently flagged as noise (`-1`) by DBSCAN. At a matched 5% scale (`contamination=0.05`, 49 outliers), both models agreed on **36 of 49 users (73.5%)**.
- **PCA 2D Projection**: Retained **57.74%** of total variance (`PC1 = 30.25%`, `PC2 = 27.49%`), showing clear radial separation between the dense mainstream cluster and peripheral outliers.
- **Outlier Archetypes**: Flagged users primarily exhibited extreme nightlife ratings (e.g., `User 667` at `4.44`, `User 602` at `4.10`, `User 275` at `3.91`), extreme museum ratings (`User 323` at `4.22`), or extreme park/restaurant ratings (`User 813` at `4.64`, `User 916` at `4.62`).

## Conclusion
Combining tree-based isolation (**Isolation Forest**) with density-based clustering (**DBSCAN**) provides a reliable, unsupervised two-tier risk scoring framework: high-confidence consensus outliers can be routed to immediate moderation review, while broader density-noise profiles can be placed on a secondary watchlist.
