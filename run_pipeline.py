from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ad_opportunity_engine.pipeline import AdvertisingOpportunityPipeline, PipelineConfig


def main() -> None:
    config = PipelineConfig(
        data_path=PROJECT_ROOT / "Data" / "online_advertising_performance_data.csv",
        output_dir=PROJECT_ROOT / "output",
    )
    results = AdvertisingOpportunityPipeline(config).run()

    best_model = results["metrics"].iloc[0]
    print("Pipeline completed")
    print(f"Rows used: {results['audit']['clean_rows']}")
    print(f"Best model: {best_model['model']}")
    print(f"RMSE: {best_model['rmse']:.6f}")
    print(f"R2: {best_model['r2']:.6f}")
    print("Top opportunities:")
    for _, row in results["opportunities"].head(5).iterrows():
        print(
            f"- {row['setup_label']} | {row['priority_band']} | uplift={row['estimated_revenue_uplift']:.2f}"
        )


if __name__ == "__main__":
    main()
