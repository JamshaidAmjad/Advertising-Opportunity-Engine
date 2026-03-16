# Advertising Opportunity Engine

This repository implements the university data science project using the approved online advertising dataset and proposal. The project predicts click-through rate (CTR), evaluates alternative regression models, and ranks underperforming campaign setups as optimization opportunities.

## Run the project

```bash
python3 run_pipeline.py
```

The script writes all generated artifacts to `output/`.

## Project structure

- `Data/online_advertising_performance_data.csv`: source dataset
- `src/ad_opportunity_engine/pipeline.py`: OOP pipeline implementation
- `run_pipeline.py`: executable entry point
- `PROJECT_REPORT.md`: IMRaD-style report
- `output/figures/`: generated plots
- `output/tables/`: cleaned data, model metrics, predictions, hypotheses, and opportunity ranking
- `output/summary.json`: compact summary for reporting

## Implemented pipeline components

- `DataRetriever`: loads and validates the CSV input
- `DataPreprocessor`: removes duplicates, fixes missing values, parses dates, and filters invalid rows
- `FeatureEngineer`: derives CTR, CPC, conversion rate, ROI, and modeling features
- `ModelTrainer`: compares Linear Regression, Gradient Boosting, and Random Forest
- `OpportunityEngine`: scores campaign setups using predicted-vs-actual CTR gaps
- `Visualizer`: saves colorblind-friendly charts for the report
- `HypothesisTester`: runs the main statistical tests

## Main outputs

- `output/tables/model_metrics.csv`
- `output/tables/opportunity_ranking.csv`
- `output/tables/hypothesis_tests.csv`
- `output/figures/ctr_distribution.png`
- `output/figures/ctr_by_engagement.png`
- `output/figures/ctr_by_placement.png`
- `output/figures/temporal_ctr_trend.png`
- `output/figures/correlation_heatmap.png`
- `output/figures/top_opportunities.png`
