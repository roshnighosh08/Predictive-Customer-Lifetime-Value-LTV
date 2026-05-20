# Customer Lifetime Value Analysis and Future Spending Prediction

## Project Title
**Predictive Customer Lifetime Value (CLV) Modeling and Behavioral Stratification Pipeline via Supervised Regression Learning**

---

## Business Problem
For modern consumer brands, funding continuous customer acquisition campaigns is highly capital-intensive and less efficient than unlocking revenue hidden within their existing customer base. To shift from defensive retention to active growth, organizations must accurately calculate **Customer Lifetime Value (CLV)** and predict future account spend.

This project implements a machine learning pipeline to estimate customer values and predict future spending. By mapping these financial horizons, the business can identify top accounts, isolate valuable but at-risk clients, and deploy highly targeted cross-selling campaigns that directly improve enterprise profit margins.

This is a **regression problem** because our target variable (`FutureSpending`) is continuous, numeric, and financial, rather than a discrete classification label.

---

## Dataset Description

### Data Structural Profile
The asset comprises historical multi-tier account summary records, logging 1,400 continuous consumer logs with demographic, digital engagement, and multi-year purchase footprints.

### Feature Matrix Definitions
* **CustomerID:** Unique corporate index tracking key values.
* **Age / AnnualIncome:** Demographic variables mapping the buyer's consumer profile.
* **WebsiteVisits / AppSessions:** Behavioral vectors logging interface interaction volumes.
* **PreviousOrders:** The total historical transaction invoice count executed by the user.
* **AverageOrderValue:** The baseline financial mean spending value logged per check-out event.
* **DaysSinceLastPurchase:** Measures recency, tracking the time elapsed since the user's last invoice transaction.
* **ReturnRate / CancellationRate:** Operational friction vectors tracking order returns and cancellations.
* **LoyaltyTier:** Categorical indicator grouping accounts into structural tiers (e.g., Bronze, Silver, Gold).
* **DiscountUsedLastCampaign:** Binary categorical flag indicating if the user redeemed a discount offer recently.
* **Year1Spending ($X_{10}$):** The foundational baseline financial year expenditure profile.
* **FutureSpending ($Y$ - Target Variable):** The future numeric spending trajectory of the customer over the following measurement window.

---

## Data Cleaning and Feature Engineering Summary
To build a highly accurate machine learning pipeline, we completed the following workflow steps:

1.  **Imputation Matrix Tuning:** We filled missing fields inside `AnnualIncome` (9 values) and `AverageOrderValue` (10 values) using their respective column medians, keeping the data complete without distorting the overall distributions.
2.  **Structural Interaction Engineering:** We combined digital channels into a single `EngagementScore` feature ($\text{WebsiteVisits} + \text{AppSessions}$) to capture overall digital activity.
3.  **Intensity Extraction Vector:** We calculated a `SpendingIntensity` feature ($\text{Year1Spending} / (\text{PreviousOrders} + 1)$) to isolate high-value transaction behavior.
4.  **Deduplication Validation:** We ran a complete duplicate check, verifying that no duplicate account indices were present.

---

## EDA Insights
* **The Revenue Pareto Long Tail:** The target `FutureSpending` metric is heavily right-skewed, confirming that a small group of premium buyers drives the majority of the firm's long-term revenue.
* **The Power of Past Purchases:** Scatter plots show a strong, direct linear relationship between `Year1Spending` and `FutureSpending`, making past spending our most reliable predictive indicator.
* **Friction Metrics Impact:** Higher return and cancellation rates are strongly correlated with reduced future spending, highlighting how operational friction directly limits long-term customer value.

---

## Customer Segmentation Summary
We divided the customer base into four strategic behavioral segments based on historical spending habits and engagement patterns:

* **High-Value VIPs:** Accounts with first-year spend crossing the $40,000 mark. These clients show strong baseline loyalty and require premium service models.
* **At-Risk Valuable Accounts:** Customers with high spending history (over $15,000) who have gone quiet for more than 180 days. This segment represents a critical retention risk.
* **Core Medium-Value Customers:** The baseline group of customers showing steady, average spending and consistent engagement.
* **Low-Engagement Buyers:** Low-volume accounts spending under $5,000, driven mostly by discounts.

---

## Regression Model Summary and Evaluation
We built and tested two machine learning models to forecast future customer spending. The performance metrics across the test data highlight strong predictive accuracy:

### 1. Parametric Linear Regression Pipeline
* **Mean Absolute Error (MAE):** `$1,058.77` (On average, our spending predictions are off by roughly $1,058).
* **Root Mean Squared Error (RMSE):** `$1,421.30`
* **R² Score (Variance Explained):** **`0.9133`** (The model successfully accounts for **91.33%** of the variance in future spending).

### 2. Decision Tree Regressor Model (Max Depth = 5)
* **Mean Absolute Error (MAE):** `$1,257.66`
* **Root Mean Squared Error (RMSE):** `$1,698.40`
* **R² Score (Variance Explained):** `0.8812`

### Final Model Selection
The **Linear Regression model** was selected for production deployment. It delivered the highest variance capture (**91.33% R²**) along with the lowest prediction error, outperforming the decision tree model across all validation checks.

---

## Final LTV Growth Strategy

We recommend the following data-driven strategies based directly on our spending predictions and customer segments:

### 1. White-Glove Retention for High-Value VIPs
* **Actionable Recommendation:** *High-Value VIP accounts generate the majority of enterprise profits but remain major targets for competitor poaching. The business must deploy white-glove loyalty initiatives, providing them with dedicated account managers, complimentary premium upgrades, and zero-fee logistics to maximize lifetime retention.*

### 2. High-Priority Win-Back Campaigns for At-Risk Accounts
* **Actionable Recommendation:** *At-Risk Valuable Accounts show strong historical value but have been inactive for over 180 days. The company should launch automated outbound campaigns offering personalized high-value product bundles at a direct 20% discount to reactivate these premium accounts.*

### 3. Cross-Category Upselling for Core Customers
* **Actionable Recommendation:** *Core Medium-Value Customers show steady spending but narrow product focus. The marketing engine should use automated cross-category product recommendations alongside incremental spending rewards (e.g., "Spend $200 more this quarter to unlock Gold Tier status") to scale up their customer lifetime value.*

### 4. Low-Cost Automations for Low-Engagement Buyers
* **Actionable Recommendation:** *Low-Engagement Buyers spend minimal capital and display high discount sensitivity. The business should move these accounts to fully automated, low-cost marketing channels, avoiding expensive custom offers that cut into profit margins without driving true growth.*

---

## How to Run the Project

1. Clone this repository down to your computer workspace.
2. Confirm that your data file is in the root directory named exactly: `part_5_customer_ltv_prediction.csv`
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
