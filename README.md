# 🎯 Customer Segmentation for Marketing Using K-Means & Autoencoders

<p align="center">
  <img src="https://drive.google.com/uc?id=1OjWCpwRHlCSNYaJoUUd2QGryT9CoQJ5e" width="800" alt="Customer Segmentation Banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?style=flat-square&logo=tensorflow" />
  <img src="https://img.shields.io/badge/Scikit--learn-KMeans-green?style=flat-square&logo=scikit-learn" />
  <img src="https://img.shields.io/badge/Unsupervised-ML-purple?style=flat-square" />
  <img src="https://img.shields.io/badge/Domain-Marketing-red?style=flat-square" />
</p>

---

## 📊 Project Overview

This project implements an advanced **unsupervised machine learning pipeline** to segment credit card customers into distinct behavioral groups, enabling marketing teams to craft targeted campaigns and personalize customer experiences.

**Business Problem:** Marketing departments struggle to treat thousands of customers individually. Without intelligent segmentation, they waste budget on generic campaigns that fail to resonate with specific customer groups.

**Solution:** Applied two state-of-the-art techniques — **K-Means Clustering** and **Autoencoder-based Dimensionality Reduction** — to discover hidden patterns in customer spending behavior, producing actionable segments for precision marketing.

**Data Source:** [Kaggle — Credit Card Customer Dataset](https://www.kaggle.com/arjunbhasin2013/ccdata)

---

## 🔑 Key Highlights

- **Dual-Method Approach**: Compared standard K-Means clustering against Autoencoder + K-Means for superior segmentation quality
- **Deep Learning Integration**: Built a custom Autoencoder neural network (17 → 7 encoding dimensions) for non-linear dimensionality reduction
- **Optimal Cluster Discovery**: Applied the Elbow Method to determine the ideal number of customer segments
- **Visual Analytics**: 2D cluster visualizations using PCA for intuitive interpretation of segments
- **8 Customer Segments** identified via K-Means, refined to **4 core segments** with Autoencoder

---

## 📈 Results & Findings

### Clustering Summary

| Method | Clusters Found | Technique Used | Best For |
|--------|---------------|----------------|----------|
| **K-Means (Direct)** | 8 segments | StandardScaler + KMeans | Baseline segmentation |
| **Autoencoder + K-Means** | 4 segments | Neural Net + KMeans | Deep feature extraction |
| **Visualization** | 2D plot | PCA (2 components) | Interpreting clusters |

### Key Dataset Insights

- **Mean customer balance:** $1,564
- **Average credit limit:** ~$4,500
- **Average tenure:** 11 years
- **Average purchases:** ~$1,000
- **Full payment rate:** Only 15% of customers pay in full
- **Two distinct purchase groups** identified: high-frequency vs. low-frequency buyers

### Top Behavioral Correlations Discovered

- `PURCHASES` strongly correlates with `ONEOFF_PURCHASES`, `INSTALLMENTS_PURCHASES`, `CREDIT_LIMIT`, and `PAYMENTS`
- `PURCHASES_FREQUENCY` and `PURCHASES_INSTALLMENT_FREQUENCY` show strong positive correlation
- Customers who make cash advances rarely make regular purchases — a distinct behavioral segment

---

## 🛠️ Technologies & Tools

**Language:** Python 3.x

| Category | Libraries |
|----------|-----------|
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn (KMeans, PCA, StandardScaler) |
| **Deep Learning** | TensorFlow, Keras |
| **Environment** | Google Colab |

**ML Techniques Applied:**
- Unsupervised Learning
- K-Means Clustering
- Elbow Method for optimal K selection
- Principal Component Analysis (PCA)
- Autoencoder Neural Networks
- Dimensionality Reduction
- Feature Normalization

---

## 📁 Dataset Description

**Source:** Kaggle — Credit Card Customer Data  
**Records:** 8,950 customers  
**Features:** 17 behavioral attributes

| Feature | Description |
|---------|-------------|
| `CUSTID` | Unique customer identifier |
| `BALANCE` | Account balance for purchases |
| `BALANCE_FREQUENCY` | How frequently balance is updated (0–1) |
| `PURCHASES` | Total amount of purchases made |
| `ONEOFF_PURCHASES` | Largest single purchase amount |
| `INSTALLMENTS_PURCHASES` | Amount purchased in installments |
| `CASH_ADVANCE` | Cash advance taken by customer |
| `PURCHASES_FREQUENCY` | Frequency of purchases (0–1) |
| `ONEOFF_PURCHASES_FREQUENCY` | Frequency of one-off purchases (0–1) |
| `PURCHASES_INSTALLMENTS_FREQUENCY` | Frequency of installment purchases (0–1) |
| `CASH_ADVANCE_FREQUENCY` | Frequency of cash advances |
| `CASH_ADVANCE_TRX` | Number of cash advance transactions |
| `PURCHASES_TRX` | Number of purchase transactions |
| `CREDIT_LIMIT` | Credit limit of customer |
| `PAYMENTS` | Amount of payment made by customer |
| `MINIMUM_PAYMENTS` | Minimum payments made |
| `PRC_FULL_PAYMENT` | Percentage of full payments made |
| `TENURE` | Tenure of credit card service (months) |

---

## 🚀 Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Loaded and inspected 8,950 credit card customer records
- Computed descriptive statistics (mean balance $1,564, avg credit limit $4,500)
- Handled missing values and outliers
- Identified extreme outliers (one customer with $40,761 single purchase)

### 2. Data Visualization
- Distribution plots (KDE) for all 17 features
- Pair plots revealing purchase behavior clusters
- Correlation heatmap identifying strong feature relationships
- Visualized the two distinct customer purchase frequency groups

### 3. Data Preprocessing
- Applied `StandardScaler` for feature normalization
- Normalized data to prepare for distance-based clustering
- Verified final data shape for model input

### 4. Optimal Cluster Selection — Elbow Method
- Iterated K-Means from 1 to 20 clusters
- Plotted inertia scores against number of clusters
- Identified elbow point at **K=7/8** for direct clustering
- Re-applied after Autoencoder to confirm optimal **K=4**

### 5. K-Means Clustering (Method 1)
- Applied K-Means with 8 clusters on scaled data
- Generated cluster center profiles for each segment
- Assigned each customer to their behavioral segment
- Analyzed cluster center characteristics

### 6. PCA Visualization (2D)
- Reduced 17 dimensions to 2 principal components
- Scatter plot colored by cluster label (8 distinct colors)
- Validated cluster separation quality visually

### 7. Autoencoder — Dimensionality Reduction (Method 2)
- Built a deep Autoencoder with:
  - **Input:** 17 features
  - **Encoding dim:** 7 (compressed representation)
  - **Hidden layers:** Dense(500) → Dense(500) → Dense(2000)
  - **Activation:** ReLU + Glorot initialization
  - **Training:** 25 epochs, batch size 128
- Extracted encoder output as new compressed feature space

### 8. Autoencoder + K-Means (Method 2 Clustering)
- Applied K-Means to Autoencoder-encoded features
- Identified **4 optimal segments** (cleaner separation)
- Re-visualized with PCA in 2D (4 distinct color clusters)
- Compared results against direct K-Means approach

---

## 🧠 Autoencoder Architecture

```
Input Layer:       17 features
      ↓
Dense Layer:       7 units (encoding_dim) — ReLU
      ↓
Dense Layer:       500 units — ReLU, Glorot init
      ↓
Dense Layer:       500 units — ReLU, Glorot init
      ↓
Dense Layer:       2000 units — ReLU, Glorot init
      ↓
[Encoded Representation: 7 dimensions]
      ↓
Dense Layer:       2000 units — ReLU
      ↓
Dense Layer:       500 units — ReLU
      ↓
Dense Layer:       500 units — ReLU
      ↓
Output Layer:      17 features (reconstruction)

Loss Function:     Mean Squared Error (MSE)
Optimizer:         SGD
Epochs:            25 | Batch Size: 128
```

---

## 💡 Business Impact & Marketing Applications

### Customer Segments & Recommended Strategies

| Segment | Profile | Marketing Strategy |
|---------|---------|-------------------|
| **High Spenders** | Large purchases, high credit limit | Premium loyalty rewards, exclusive offers |
| **Installment Buyers** | Frequent installment payments | BNPL promotions, EMI campaigns |
| **Cash Advance Users** | High cash advance frequency | Financial wellness products, credit upgrade offers |
| **Low Activity** | Low balance, rare purchases | Re-engagement campaigns, cashback incentives |

### Value Created

- **Precision Targeting:** Reach the right customer with the right message
- **Budget Optimization:** Reduce wasted ad spend on irrelevant segments
- **Revenue Growth:** Increase conversion rates through personalized offers
- **Churn Prevention:** Identify and retain low-activity customers early
- **Product Development:** Design financial products tailored to each segment

---

## 🔧 How to Run This Project

### Prerequisites
```bash
Python 3.7+
Google Colab (recommended) or Jupyter Notebook
```

### Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/Marketing-Customer-Segmentation.git

cd Marketing-Customer-Segmentation

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow keras
```

### Running the Notebook
```bash
# Option 1: Google Colab (Recommended)
# Upload the .ipynb file to Google Colab
# Mount Google Drive and update dataset path

# Option 2: Local Jupyter
jupyter notebook Marketing_Department_Solution.ipynb
```

### Quick Start
1. Download dataset from [Kaggle](https://www.kaggle.com/arjunbhasin2013/ccdata)
2. Update the CSV file path in Cell 12
3. Run all cells sequentially
4. Examine cluster visualizations in Tasks 6 and 9

---

## 📚 Key Learnings

- Unsupervised ML requires domain expertise to interpret and validate results
- Autoencoders capture non-linear patterns that PCA cannot detect
- The Elbow Method is a practical heuristic, not an absolute rule
- Feature normalization is critical for distance-based algorithms like K-Means
- Visualizing high-dimensional data with PCA makes results interpretable to business stakeholders

---

## 🔮 Future Enhancements

- [ ] Add DBSCAN and Hierarchical Clustering for comparison
- [ ] Build interactive customer segment dashboard (Streamlit/Dash)
- [ ] Implement real-time customer scoring API
- [ ] Add RFM (Recency, Frequency, Monetary) feature engineering
- [ ] Integrate SHAP values for segment explainability
- [ ] Build customer lifetime value prediction model
- [ ] Create automated segment re-assignment pipeline
- [ ] Add silhouette score analysis for cluster quality validation

---

## 👨‍💻 About the Developer

Passionate about applying AI and data science to solve real marketing and business challenges. This project demonstrates expertise in unsupervised learning, deep learning, and translating complex models into actionable business strategies.

**Connect with me:**
- LinkedIn: [https://www.linkedin.com/in/rony-zeenaldeen-b288112ab/]
- GitHub: [https://github.com/Rony-ZenAlden/]
- Email: [ronizenalden@gmail.com]

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgments

- **Dataset:** [Kaggle — Credit Card Customer Data by Arjun Bhasin](https://www.kaggle.com/arjunbhasin2013/ccdata)
- **Inspiration:** Real-world marketing analytics and customer intelligence challenges
- **References:** Wikipedia Elbow Method, GeeksForGeeks K-Means

---

**⭐ If you found this project useful, please star the repository!**

---
*Last Updated: February 2026*
