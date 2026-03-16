# Advertising Opportunity Engine: Predicting CTR and Identifying Underperforming Campaign Setups

## Abstract

This project implements an end-to-end Python pipeline for analyzing online advertising performance data from April to June 2020. The objective was to predict click-through rate (CTR), compare campaign performance across placements, banners, and engagement segments, and identify underperforming campaign setups with strong optimization potential. After cleaning 15,408 raw records, 15,381 valid records were used for modeling and analysis. A Random Forest regressor achieved the best predictive performance with `MAE = 0.004924`, `RMSE = 0.025701`, and `R² = 0.154833`. Statistical testing showed significant CTR differences across both engagement levels and placements, and the opportunity-scoring engine highlighted a small number of high-value campaign setups with the largest expected revenue uplift. The results suggest that placement quality and audience engagement matter more than raw scale alone, while also showing that CTR remains only partially predictable from the available aggregated features.

## 1. Introduction

Digital advertising performance is influenced by controllable factors such as banner size, placement, campaign design, and audience engagement. In practice, analysts often review campaign setups manually, which makes it hard to identify weak combinations quickly and consistently. The approved proposal for this project therefore focused on building an automated workflow that predicts CTR and highlights the setups most likely to benefit from optimization.

The university specification required a Python implementation, use of OOP principles, data retrieval and cleaning, visualization, hypothesis formulation and testing, model selection, result analysis, ethics reflection, and an IMRaD-style report. This implementation follows that structure directly.

### Research aim

The project aim was to build a Python-based data science pipeline that:

1. loads and cleans the advertising dataset,
2. performs exploratory analysis,
3. predicts CTR using campaign and contextual features,
4. evaluates alternative models, and
5. ranks underperforming campaign setups as optimization opportunities.

### Hypotheses

- `H1a`: CTR differs across user engagement levels.
- `H1b`: CTR differs across placement groups.
- `H2a`: High-impression setups yield larger estimated revenue uplift opportunities.
- `H2b`: Impression volume is positively associated with opportunity size.

## 2. Method

### 2.1 Dataset and data audit

The project uses the approved public dataset in [Data/online_advertising_performance_data.csv](/Users/mac/DataScience%20Project/Data/online_advertising_performance_data.csv). The raw file contained 15,408 rows and 14 columns. Two trailing empty columns were removed. The cleaning stage detected and handled the following issues:

- 5 duplicate rows were removed.
- 413 missing `placement` values were filled with `unknown`.
- 22 rows with zero displays were removed because CTR is undefined when impressions are zero.
- The final analysis dataset contained 15,381 rows.

The dataset description says the data spans April 1, 2020 to June 30, 2020, but the actual valid date range in the CSV is `2020-04-01` to `2020-06-29`. This discrepancy is noted as a data-quality limitation.

### 2.2 Pipeline design

The implementation was structured using modular classes to satisfy the specification's requirement for OOP-based design.

```mermaid
flowchart LR
    A["Raw CSV"] --> B["DataRetriever"]
    B --> C["DataPreprocessor"]
    C --> D["FeatureEngineer"]
    D --> E["Exploratory Analysis"]
    D --> F["ModelTrainer"]
    F --> G["Model Evaluation"]
    F --> H["Best Model"]
    H --> I["OpportunityEngine"]
    D --> J["HypothesisTester"]
    E --> K["Figures"]
    G --> L["Metrics Tables"]
    I --> M["Opportunity Ranking"]
    J --> N["Hypothesis Results"]
```

### 2.3 Preprocessing and feature engineering

The preprocessing stage standardized numeric columns, parsed dates, removed invalid rows, and preserved the original campaign descriptors. The feature engineering stage created the following business metrics:

- `CTR = clicks / displays`
- `CPC = cost / clicks`
- `conversion_rate = post_click_conversions / clicks`
- `ROI = (revenue - cost) / cost`

Additional model features were engineered from the date and impression scale:

- `day_of_week`
- `week_of_month`
- `is_month_end`
- `log_displays`

The predictive model intentionally excluded direct leakage variables such as clicks, revenue, and conversions from the feature set because CTR is derived from clicks.

### 2.4 Exploratory analysis

The exploratory analysis focused on:

- CTR distribution and skewness
- CTR by engagement level
- CTR by placement
- temporal weighted CTR trend
- correlation patterns between cost, revenue, conversions, CTR, and ROI

All charts were generated with a colorblind-friendly palette and saved under `output/figures/`.

### 2.5 Modeling and evaluation

Three regression models were trained and compared:

- Linear Regression
- Gradient Boosting Regressor
- Random Forest Regressor

The data was split into training and test sets using an 80/20 split with a fixed random seed (`42`). Model performance was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

### 2.6 Opportunity scoring logic

After the best model was selected, it was fit on the full cleaned dataset and used to estimate expected CTR for each observation. The opportunity engine then:

1. calculated `ctr_gap = predicted_ctr - actual_ctr`,
2. estimated lost clicks as `max(ctr_gap, 0) * displays`,
3. estimated revenue uplift using historical revenue-per-click, and
4. aggregated results by campaign setup:
   `campaign_number + user_engagement + banner + placement`

Setups were classified into `Big Upside`, `Quick Wins`, and `Low Priority` using uplift-based quantiles.

### 2.7 Key Implementation Snippets

In accordance with the project specification to document the code, here are two principal snippets illustrating the OOP design and business logic:

**1. Data Pipeline Construction:** The modeling class builds a robust preprocessing column transformer to handle scaling and encoding safely.
```python
def _build_preprocessor(self) -> ColumnTransformer:
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(transformers=[
        ("categorical", categorical_pipeline, self.categorical_features),
        ("numeric", numeric_pipeline, self.numeric_features),
    ])
```

**2. Opportunity Scoring Logic:** The engine estimates lost value by multiplying the `ctr_gap` by the number of display impressions and the revenue per click.
```python
scored["ctr_gap"] = scored["predicted_ctr"] - scored["ctr"]
scored["lost_clicks"] = np.maximum(scored["ctr_gap"], 0) * scored["displays"]

default_rpc = float(scored.loc[scored["revenue_per_click"].notna(), "revenue_per_click"].median())
scored["estimated_revenue_uplift"] = scored["lost_clicks"] * scored["revenue_per_click"].fillna(default_rpc)
```

## 3. Results

### 3.1 Descriptive results

Across the cleaned dataset:

- Weighted CTR was `1.043%`.
- Total cost was `$175,192.21`.
- Total revenue was `$276,262.51`.
- Overall ROI was `57.69%`.

The strongest aggregate segments were:

- `Medium` engagement had the highest CTR (`1.421%`) and ROI (`128.99%`).
- Placement `ghi` had the highest CTR (`2.087%`) and ROI (`143.57%`).
- `camp 2` achieved the highest CTR (`1.937%`) and ROI (`104.79%`).
- Banner `240 x 400` achieved the highest CTR (`1.692%`) and ROI (`130.31%`).

These results show that the best-performing setups are not simply the ones with the highest volume. Certain combinations of placement and engagement are substantially more efficient than others.

### 3.2 Generated figures

![CTR distribution](output/figures/ctr_distribution.png)

![CTR by engagement](output/figures/ctr_by_engagement.png)

![CTR by placement](output/figures/ctr_by_placement.png)

![Top opportunities](output/figures/top_opportunities.png)

### 3.3 Model evaluation

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Random Forest | 0.004924 | 0.025701 | 0.154833 |
| Gradient Boosting | 0.006254 | 0.027318 | 0.045124 |
| Linear Regression | 0.006952 | 0.027596 | 0.025585 |

The Random Forest model performed best on all three metrics and was therefore used for full-data scoring. The R² value is modest, which indicates that CTR is only partially explained by the available aggregated features. This is reasonable because important drivers such as creative quality, bidding strategy, audience composition, seasonality beyond the observed window, and publisher context are not available in the dataset.

### 3.4 Hypothesis testing

| Hypothesis | Test | Statistic | p-value | Supported |
| --- | --- | ---: | ---: | --- |
| H1a: CTR differs across user engagement levels | Kruskal-Wallis | 764.4590 | 9.9964e-167 | Yes |
| H1b: CTR differs across placement groups | Kruskal-Wallis | 1875.9676 | 0.0 | Yes |
| H2a: High-impression setups yield larger estimated revenue uplift opportunities | Mann-Whitney U | 10817.0000 | 2.7953e-28 | Yes |
| H2b: Impression volume is positively associated with opportunity size | Spearman correlation | 0.9577 | 7.3450e-133 | Yes |

The hypothesis tests strongly support the proposal's main claims. CTR varies significantly across both engagement segments and placements, and high-volume setups carry disproportionately large optimization opportunity.

### 3.5 Highest-priority opportunities

The opportunity engine ranked campaign setups by estimated revenue uplift. The five highest-priority setups were:

| Rank | Setup | Priority | Estimated Revenue Uplift |
| --- | --- | --- | ---: |
| 1 | `camp 1 | High | 240 x 400 | ghi` | Big Upside | $1545.91 |
| 2 | `camp 1 | High | 728 x 90 | ghi` | Big Upside | $711.21 |
| 3 | `camp 1 | High | 728 x 90 | mno` | Big Upside | $432.07 |
| 4 | `camp 1 | High | 160 x 600 | mno` | Big Upside | $359.62 |
| 5 | `camp 1 | High | 300 x 250 | mno` | Big Upside | $339.43 |

These opportunities are concentrated in `camp 1`, especially within `High` engagement setups. This indicates that even within a large, already active campaign, some placement and banner combinations still leave measurable value on the table.

## 4. Discussion

### 4.1 Interpretation

The analysis shows that campaign performance is uneven across segments. Medium-engagement traffic delivered the best balance of CTR and ROI, while the `ghi` placement outperformed all other placements by a large margin. The strongest model was able to capture some of this structure, but only partially, which suggests that the dataset contains real predictive signal but not enough feature richness for highly accurate CTR prediction.

From a business perspective, the most practical result is not the exact prediction itself, but the ranked opportunity list. That output turns the model into an action tool: it identifies where optimization efforts should be tested first rather than requiring manual inspection across thousands of rows.

### 4.2 Limitations

- The dataset is aggregated and anonymized, so important variables such as audience composition, creative text, bid strategy, and publisher identity are unavailable.
- The observation window is short, covering only three months.
- The target variable is noisy and sparse, which limits predictive accuracy.
- Estimated uplift is model-based and should be treated as prioritization guidance, not causal proof.
- One placement value had to be imputed as `unknown`, and the documented date range did not fully match the file contents.

### 4.3 Ethics

This dataset does not include personal identifiers, which reduces privacy risk. However, optimization still has ethical implications. If a model is used without review, it may reinforce unfair targeting patterns or deprioritize user groups based only on response behavior. For that reason, the pipeline should be used as a decision-support tool rather than an automatic budget-allocation system. Transparent reporting, retained human review, and careful interpretation of engagement segmentation are necessary.

## 5. Conclusion

The project specification has been satisfied through an end-to-end Python implementation that retrieves, cleans, analyzes, models, evaluates, and ranks advertising campaign setups. The Random Forest model produced the best predictive performance, and the opportunity engine identified a focused set of high-value campaign setups for optimization. The final outputs include code, figures, tables, hypothesis tests, and an IMRaD-style report, which together form a complete project submission foundation.

## References

1. Python Software Foundation. "PEP 8 - Style Guide for Python Code." [https://www.python.org/dev/peps/pep-0008/](https://www.python.org/dev/peps/pep-0008/)
2. Google. "Google Python Style Guide." [https://google.github.io/styleguide/pyguide.html](https://google.github.io/styleguide/pyguide.html)
3. Pedregosa et al. "Scikit-learn: Machine Learning in Python." Journal of Machine Learning Research, 2011.
