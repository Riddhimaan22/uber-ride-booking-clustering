# Clustering Uber Trips Based on Hours / Time of Day

Unsupervised discovery of diurnal demand regimes in 150,000 Uber ride bookings from the National Capital Region (NCR), using cyclical time encoding, a smoothed demand-density feature, and four clustering algorithms: **K-Means, Gaussian Mixture Models (GMM), DBSCAN and Ward Agglomerative Clustering**.

> CS306 Machine Learning Mini Project, Riddhimaan S Mahesh (Roll No. 2401160)

## Project Objective

Fixed clock blocks (for example 00–06, 06–12, 12–18, 18–24) cut straight through rush hours and ignore how demand actually changes. This project asks whether the natural time-of-day regimes of ride-hailing demand can be discovered from booking timestamps alone, and how those regimes can be used for driver allocation, surge pricing and fleet maintenance.

Only the booking **Date** and **Time** are used to build clustering features. Fare, distance, vehicle type, ratings and locations are deliberately excluded to stay within the topic of time-of-day clustering.

## Dataset

[Uber Ride Analytics Dashboard](https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard) (`ncr_ride_bookings.csv`) by Yash Dev Laddha.

| Property | Value |
|---|---|
| Records / features | 150,000 rows × 21 columns |
| Period | 1 Jan 2024 – 30 Dec 2024 (365 unique dates) |
| Missing Date / Time values | 0 |
| Exact duplicate rows | 0 (148,767 unique Booking IDs, so 1,233 IDs are reused) |
| Weekday vs weekend | about 410 vs 413 trips/day, so daily demand is stationary |

All booking statuses are kept (Completed, No Driver Found, Cancelled by Customer or Driver, Incomplete). Dropping rows with missing fares or ratings would remove 38% of the data and hide demand exactly when driver shortages occur.

## Methodology

### 1. Exploratory Data Analysis
Hourly and day-of-week distributions, an hour × day-of-week heatmap, and a weekday vs weekend comparison. Demand is bimodal: a flat night floor (00:00–04:00, about 1,355 trips/hr), a morning peak at 10:00 (9,577), a midday dip at 13:00 (5,470, 42.9% below 10:00) and a global peak at 18:00 (12,397, 9.38× the 04:00 minimum).

### 2. Feature Engineering
- **Cyclical encoding.** Each timestamp becomes a decimal hour `t = h + m/60 + s/3600` and is mapped to the unit circle so that 23:59 and 00:01 are close:

  `Hour_Sin = sin(2πt/24)`, `Hour_Cos = cos(2πt/24)`
- **Smooth_Demand.** The day is split into 144 ten-minute bins, booking counts are computed, and a circularly wrapped Gaussian filter (`gaussian_filter1d`, σ = 3 bins, `mode="wrap"`) is applied. Each trip receives its bin's smoothed density. Features are standardised with `StandardScaler`.
- **Circular statistics.** Clusters are summarised with a circular mean time and a wrap-around window found from the largest empty gap, so windows such as 22:00 – 06:50 are reported correctly.

### 3. Experiments

| Stage | Features | Algorithms |
|---|---|---|
| I: Baseline trip clustering | `Hour_Sin`, `Hour_Cos` | K-Means (K = 2–10), GMM, DBSCAN, Ward |
| II: Demand-aware trip clustering | `Hour_Sin`, `Hour_Cos`, `Smooth_Demand` | K-Means (K = 2–8), Ward |
| III: Hour-level demand tiers | Hourly booking volume (24 points) | K-Means (K = 2–5) |

All models use `random_state=42`. Internal metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz) are computed on a fixed random benchmark sample of 5,000 bookings. Ward is run on random subsamples (3,000 for Stage I and 5,000 for Stage II) because its O(n²) distance matrix is infeasible for 150,000 rows.

## Results

### Model comparison

| Model | Feature space | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Finding |
|---|---|---:|---:|---:|---:|---|
| K-Means | Cyclical | 4 | 0.5206 | 0.6510 | 8,625.8 | Equal-ish arcs; splits the 18:00 peak |
| GMM | Cyclical | 4 | 0.5136 | 0.6726 | 8,009.6 | Soft boundaries; same arcs as K-Means |
| DBSCAN (ε = 0.0005) | Cyclical | 301 | 0.1948 | 0.3891 | 91.3 | Density chaining; 299 micro-clusters |
| Ward (n = 3,000) | Cyclical | 4 | 0.4876 | 0.6481 | 4,349.3 | Dendrogram confirms four arcs |
| **K-Means (improved)** | Demand-aware | 4 | 0.4890 | 0.7293 | 5,622.0 | **Best trip-level model** |
| Ward (n = 5,000, improved) | Demand-aware | 4 | 0.4794 | 0.7131 | 5,499.0 | Reproduces the same regimes |
| 24-hour K-Means | Hourly volume | 4 | 0.6500 | 0.4594 | 134.4 | Best hour-level model |

A slightly lower Silhouette in the demand-aware model is expected. Cyclical K-Means scores well simply because any symmetric cut of a ring is compact. Adding density moves the boundaries onto real demand changes. Scores from different feature spaces should be compared within each stage, not across stages.

### Stage II: four operational regimes (Demand-Aware K-Means, K = 4)

| Regime | Window | Trips | Share | Avg density (per 10 min) |
|---|---|---:|---:|---:|
| Late Night / Off-Peak | 22:00 – 06:50 | 21,244 | 14.16% | 549.2 |
| Morning Commute & Peak | 06:50 – 12:00 | 39,214 | 26.14% | 1,295.9 |
| Midday Lull & Afternoon | 12:00 – 16:20 | 30,857 | 20.57% | 1,229.4 |
| Evening Rush Peak | 16:20 – 22:00 | 58,685 | 39.12% | 1,734.3 |

### Stage III: 24-hour demand tiers (K-Means, K = 4)

| Tier | Hours | Avg trips/hr |
|---|---|---:|
| Off-Peak Night | 00–05, 23 | 1,760.6 |
| Shoulder / Midday Dip | 06, 07, 13, 22 | 5,130.3 |
| Moderate Daytime | 08, 09, 11, 12, 14, 15, 21 | 7,689.6 |
| Peak Rush Hours | 10, 16–20 | 10,554.7 |

Hour 10:00 is grouped with the evening peak, and the 13:00 trough with the shoulder hours. K = 5 scores slightly higher (Silhouette 0.6746), but K = 4 was kept because it gives four interpretable pricing and staffing levels.

### Key Findings
- **Pure circular K-Means splits the 18:00 evening peak** (boundary at 18:55) and groups the dead hours after 02:00 with the 07:00–09:00 commute.
- **DBSCAN fails through density chaining.** Even at 04:00 there are about 22 bookings per minute, so density never drops to zero on the ring. The result is two mega-clusters (81,431 and 44,228 trips) plus about 299 meaningless fragments. Its low Davies-Bouldin value (0.3891) is misleading.
- **Adding `Smooth_Demand` fixes peak splitting.** Boundaries (06:50, 12:00, 16:20, 22:00) follow the demand curve, and the hourly crosstab shows hours 07–11 and 17–21 each fall 100% in a single regime.
- **Ward independently confirms the same four regimes**, so the result is not an artefact of K-Means initialisation.
- **65.26% of all trips occur in the morning and evening peak regimes**, and the evening regime has 3.16× the booking density of late night.

## Operational Applications

| Domain | Suggested action |
|---|---|
| Driver shifts | Login bonuses about 30 min before peak onset (06:20, 15:50) |
| Surge pricing | Restrict surge to Tier 4 hours; discount the midday lull |
| EV charging / maintenance | Schedule during 00:00–04:30 and 12:30–14:00 |
| Support rostering | Scale agents with the four regime transitions |
| Promotions | Midday offers to shift flexible riders away from the evening bottleneck |

## Repository Structure

```text
uber-ride-booking-clustering/
│
├── Dataset/
│   └── ncr_ride_bookings.csv      # download from Kaggle (not redistributed)
│
├── main_program.ipynb             # full analysis: EDA, features, all clustering stages
├── CS306_Uber_Time_Clustering_Report_2401160.pdf   # technical report
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/Riddhimaan22/uber-ride-booking-clustering.git
   cd uber-ride-booking-clustering
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download `ncr_ride_bookings.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard) and place it in `Dataset/`.
4. Launch Jupyter and run `main_program.ipynb` from top to bottom:
   ```bash
   jupyter notebook
   ```
   The notebook currently reads the dataset from an absolute local path. Change the path in the first code cell to `Dataset/ncr_ride_bookings.csv` before running.

## Technologies Used

Python, NumPy, Pandas, SciPy, Scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Limitations

- Time of day is modelled across the whole NCR. Conditioning on pickup hubs would separate residential from commercial demand patterns.
- Seasonality, holidays and weather are not modelled.
- Ward clustering uses subsamples (3,000 and 5,000 rows) and the validation metrics use a 5,000-row sample.
- No ground-truth labels exist, so evaluation relies on internal indices, which measure geometry rather than business usefulness.
- 1,233 repeated Booking IDs were not removed.
- Future work: overlay No Driver Found rate, cancellations and Avg VTAT on the regimes to quantify unmet demand.

## Dataset Attribution and License

This project uses the [Uber Ride Analytics Dashboard](https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard) dataset created and published by **Yash Dev Laddha** on Kaggle, used strictly for academic analysis. The raw CSV is not redistributed here. Please download it from the link above and check the license terms listed on the Kaggle page (creativecommons.org/licenses/by-sa/4.0/ is cited by the author) before redistributing or adapting the data.

## Author

**Riddhimaan S Mahesh**
B.Tech Computer Science and Engineering, Indian Institute of Information Technology, Guwahati
GitHub: https://github.com/Riddhimaan22

---

Developed as the CS306 Machine Learning mini project.
