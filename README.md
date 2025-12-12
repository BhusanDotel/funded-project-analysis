# Funded Development Projects - Machine Learning Analysis

A comprehensive machine learning pipeline for analyzing Funded (International Aid Transparency InitFundedve) development projects using clustering and classification techniques.

---

## 📋 About This Project

This project analyzes **874 funded development projects** from Nepal to:

1. **Cluster** projects, donor agencies, and sectors based on funding patterns
2. **Predict** key project outcomes using machine learning models
3. **Visualize** patterns and relationships in development aid data

### Dataset Features

- **Project Information**: Title, status, duration
- **Financial Data**: Total commitments, disbursements
- **Stakeholders**: Donor agencies, sectors
- **Timeline**: Start year, end year

---

## 🚀 How to Run

### Prerequisites

```bash
# Install required packages
pip install -r requirements.txt
```

### Running the Analysis

#### Option 1: Full ML Pipeline

```bash
python main.py
```

#### Option 2: Research Objectives Analysis

```bash
python objective_extractor.py
```

---

## 📁 Project Structure

```
ML/
├── main.py                    # Main ML pipeline
├── objective_extractor.py     # Research objectives analysis
├── funded_project.csv         # Dataset
├── requirements.txt           # Dependencies
├── README.md                  # This file
│
├── data_loader.py         # Data loading functions
├── preprocessing.py       # Data cleaning & feature engineering
├── clustering.py          # K-Means clustering
├── classification.py      # ML classification models
├── visualization.py       # Plotting functions
├── metrics.py             # Evaluation metrics
└── utils.py               # Utility functions
│
└── assets/                    # Generated outputs
    ├── elbow_method.png
    ├── cluster_visualization.png
    ├── confusion_matrices.png
    ├── feature_importance.png
    ├── analysis_summary.txt
    ├── model_performance.csv
    ├── clustered_projects.csv
    ├── feature_importance.csv
    ├── advanced_metrics_table.csv
    └── objective_results.txt
```

---

## 📜 Script Descriptions

### `main.py` - Full ML Pipeline

The main analysis script that performs:

| Step | Description                                                        |
| ---- | ------------------------------------------------------------------ |
| 1    | **Data Loading** - Load CSV data from `funded_project.csv`         |
| 2    | **EDA** - Exploratory data analysis with visualizations            |
| 3    | **Preprocessing** - Handle missing values, feature engineering     |
| 4    | **Clustering** - K-Means with elbow method for optimal K           |
| 5    | **Classification** - Train Logistic Regression & Random Forest     |
| 6    | **Evaluation** - Accuracy, Precision, Recall, F1, Confusion Matrix |
| 7    | **Export** - Save all results to `assets/` folder                  |

**Output Files:**

- `elbow_method.png` - Elbow curve for optimal clusters
- `cluster_visualization.png` - 2D cluster scatter plots
- `confusion_matrices.png` - Model confusion matrices
- `feature_importance.png` - Random Forest feature importance
- `model_performance.csv` - Model metrics comparison
- `advanced_metrics_table.csv` - Detailed metrics (MCC, AUC, etc.)

---

### `objective_extractor.py` - Research Objectives Analysis

Focused analysis addressing two specific research objectives:

#### **OBJECTIVE 1: Clustering Analysis**

> Cluster projects, donor agencies, and sectors based on funding patterns, contributions, duration, and disbursement efficiency.

| Entity         | Clusters | Basis                                            |
| -------------- | -------- | ------------------------------------------------ |
| Projects       | 4        | Commitments, disbursements, duration, efficiency |
| Donor Agencies | 5        | Total funding, avg commitment, project count     |
| Sectors        | 4        | Funding volume, project count, efficiency        |

#### **OBJECTIVE 2: Prediction Analysis**

> Predict key project outcomes using Random Forest classifier.

| Prediction Target           | Classes                        | Accuracy |
| --------------------------- | ------------------------------ | -------- |
| **Funding Level**           | High / Medium / Low            | ~85%     |
| **Project Status**          | Completed / Ongoing / Pipeline | ~70%     |
| **Disbursement Efficiency** | High / Low                     | ~75%     |

**Output Files:**

- `objective_results.txt` - Summary of all findings

---

## 📊 Key Features Analyzed

| Feature               | Description                           |
| --------------------- | ------------------------------------- |
| `total_commitments`   | Total funding committed to project    |
| `total_disbursements` | Total funding actually disbursed      |
| `disbursement_rate`   | Ratio of disbursed to committed funds |
| `project_duration`    | Years from start to end               |
| `num_donors`          | Number of donor agencies involved     |
| `num_sectors`         | Number of sectors covered             |

---

## 🛠️ Technologies Used

- **Python 3.8+**
- **pandas** - Data manipulation
- **numpy** - Numerical operations
- **scikit-learn** - Machine learning models
- **matplotlib** - Plotting
- **seaborn** - Statistical visualizations

---

## 📈 Sample Results

### Clustering (Objective 1)

```
Project Clusters:
  • Cluster 0: Low-Value / Low Efficiency (234 projects)
  • Cluster 1: High-Value / High Efficiency (156 projects)
  • Cluster 2: Medium-Value / Medium Efficiency (289 projects)
  • Cluster 3: High-Value / Low Efficiency (95 projects)
```

### Prediction (Objective 2)

```
┌─────────────────────────────────────────────────────────┐
│  Prediction Target        │  Accuracy  │  F1 Score     │
├─────────────────────────────────────────────────────────┤
│  Funding Level            │   85.2%    │   84.8%       │
│  Project Status           │   71.3%    │   69.5%       │
│  Disbursement Efficiency  │   76.4%    │   75.9%       │
└─────────────────────────────────────────────────────────┘
```

---

## 👥 Author

Machine Learning Analysis Project for Funded Development Data

---

## 📄 License

This project is for educational and research purposes.
