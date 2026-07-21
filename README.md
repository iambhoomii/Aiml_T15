# Task 15 – K-Means Clustering

## Objective

The objective of this task is to apply the K-Means clustering algorithm to discover natural groupings within the Wine dataset. The clustering results are evaluated using Silhouette Score and Inertia, profiled to understand each cluster's characteristics, and interpreted into meaningful business segments with recommended actions.

## Technologies Used

* Python 3
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

## Project Structure

```
AI_T15/
│── task15.py
│── requirements.txt
│── README.md
```

## Installation

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install the required dependencies.

```bash
pip install -r requirements.txt
```

## How to Run

Execute the following command:

```bash
python task15.py
```

## Features

* Loads the Wine dataset from Scikit-learn.
* Standardizes the dataset using `StandardScaler`.
* Applies K-Means clustering with **k = 3**.
* Evaluates clustering using **Silhouette Score** and **Inertia**.
* Profiles each cluster using feature averages.
* Assigns business-friendly names to clusters.
* Checks clustering stability across multiple random seeds.
* Recommends actions for each identified segment.
* Visualizes cluster distribution using Seaborn.

## Output

The program displays:

* Dataset preview
* Silhouette Score
* Inertia
* Cluster profiles
* Segment counts
* Stability results across different random seeds
* Recommended business actions
* Cluster distribution chart

## Learning Outcome

This task demonstrates how unsupervised machine learning can be used to identify hidden patterns in data. It also shows how clustering results can be interpreted into actionable business insights for segmentation, targeting, and decision-making.
