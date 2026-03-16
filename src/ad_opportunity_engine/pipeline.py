from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


MONTH_MAP = {"April": 4, "May": 5, "June": 6}


@dataclass
class PipelineConfig:
    data_path: Path
    output_dir: Path
    random_state: int = 42
    test_size: float = 0.2


class DataRetriever:
    """Load the raw CSV and keep a stable schema."""

    def __init__(self, data_path: Path) -> None:
        self.data_path = data_path

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.data_path)
        unnamed_columns = [col for col in df.columns if col.startswith("Unnamed:")]
        if unnamed_columns:
            df = df.drop(columns=unnamed_columns)
        return df


class DataPreprocessor:
    """Clean rows, standardize types, and derive the date column."""

    numeric_columns = [
        "day",
        "displays",
        "cost",
        "clicks",
        "revenue",
        "post_click_conversions",
        "post_click_sales_amount",
    ]

    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        cleaned = df.copy()
        audit: dict[str, Any] = {
            "raw_rows": int(len(cleaned)),
            "raw_duplicates": int(cleaned.duplicated().sum()),
            "raw_missing_placement": int(cleaned["placement"].isna().sum()),
            "zero_display_rows": int((cleaned["displays"] <= 0).sum()),
        }

        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        cleaned["placement"] = cleaned["placement"].fillna("unknown")

        for column in self.numeric_columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

        cleaned["month_num"] = cleaned["month"].map(MONTH_MAP)
        cleaned = cleaned.dropna(subset=["month_num", "day"])
        cleaned["day"] = cleaned["day"].astype(int)
        cleaned["date"] = pd.to_datetime(
            {"year": 2020, "month": cleaned["month_num"], "day": cleaned["day"]},
            errors="coerce",
        )
        cleaned = cleaned.dropna(subset=["date"])
        cleaned = cleaned[cleaned["displays"] > 0].copy()

        cleaned["campaign_number"] = cleaned["campaign_number"].astype("string")
        cleaned["user_engagement"] = cleaned["user_engagement"].astype("string")
        cleaned["banner"] = cleaned["banner"].astype("string")
        cleaned["placement"] = cleaned["placement"].astype("string")
        cleaned["month"] = cleaned["month"].astype("string")

        audit["clean_rows"] = int(len(cleaned))
        audit["dropped_rows"] = int(audit["raw_rows"] - audit["clean_rows"])
        audit["date_min"] = str(cleaned["date"].min().date())
        audit["date_max"] = str(cleaned["date"].max().date())
        return cleaned.reset_index(drop=True), audit


class FeatureEngineer:
    """Create business metrics plus modeling features."""

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        featured = df.copy()
        featured["ctr"] = featured["clicks"] / featured["displays"]
        featured["cpc"] = np.where(featured["clicks"] > 0, featured["cost"] / featured["clicks"], np.nan)
        featured["conversion_rate"] = np.where(
            featured["clicks"] > 0,
            featured["post_click_conversions"] / featured["clicks"],
            np.nan,
        )
        featured["roi"] = np.where(featured["cost"] > 0, (featured["revenue"] - featured["cost"]) / featured["cost"], np.nan)
        featured["sales_per_click"] = np.where(
            featured["clicks"] > 0,
            featured["post_click_sales_amount"] / featured["clicks"],
            np.nan,
        )
        featured["revenue_per_click"] = np.where(featured["clicks"] > 0, featured["revenue"] / featured["clicks"], np.nan)
        featured["day_of_week"] = featured["date"].dt.day_name().astype("string")
        featured["week_of_month"] = ((featured["day"] - 1) // 7 + 1).astype(int)
        featured["is_month_end"] = (featured["date"] == (featured["date"] + pd.offsets.MonthEnd(0))).astype(int)
        featured["log_displays"] = np.log1p(featured["displays"])
        return featured


class Visualizer:
    """Save project figures with a colorblind-friendly palette."""

    def __init__(self, output_dir: Path) -> None:
        self.figure_dir = output_dir / "figures"
        self.figure_dir.mkdir(parents=True, exist_ok=True)

        mpl_dir = output_dir / ".mpl_cache"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
        os.environ.setdefault("XDG_CACHE_HOME", str(mpl_dir))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        self.plt = plt
        self.sns = sns
        self.sns.set_theme(style="whitegrid", palette="colorblind")

    def _save_and_close(self, filename: str) -> None:
        self.plt.tight_layout()
        self.plt.savefig(self.figure_dir / filename, dpi=200, bbox_inches="tight")
        self.plt.close()

    def create_figures(self, df: pd.DataFrame, opportunity_df: pd.DataFrame) -> list[str]:
        created: list[str] = []

        self.plt.figure(figsize=(8, 5))
        self.sns.histplot(df["ctr"], bins=40, kde=True)
        self.plt.title("CTR Distribution")
        self.plt.xlabel("Click-through rate")
        self.plt.ylabel("Count")
        self._save_and_close("ctr_distribution.png")
        created.append("ctr_distribution.png")

        self.plt.figure(figsize=(8, 5))
        order = (
            df.groupby("user_engagement")["ctr"]
            .mean()
            .sort_values(ascending=False)
            .index
        )
        self.sns.boxplot(data=df, x="user_engagement", y="ctr", order=order)
        self.plt.title("CTR by Engagement Level")
        self.plt.xlabel("User engagement")
        self.plt.ylabel("CTR")
        self._save_and_close("ctr_by_engagement.png")
        created.append("ctr_by_engagement.png")

        placement_summary = (
            df.groupby("placement", dropna=False)
            .agg(avg_ctr=("ctr", "mean"), total_displays=("displays", "sum"))
            .sort_values("avg_ctr", ascending=False)
            .head(10)
            .reset_index()
        )
        self.plt.figure(figsize=(9, 5))
        self.sns.barplot(data=placement_summary, x="placement", y="avg_ctr")
        self.plt.title("Top Placements by Average CTR")
        self.plt.xlabel("Placement")
        self.plt.ylabel("Average CTR")
        self._save_and_close("ctr_by_placement.png")
        created.append("ctr_by_placement.png")

        temporal = (
            df.groupby("date")
            .agg(total_clicks=("clicks", "sum"), total_displays=("displays", "sum"))
            .assign(weighted_ctr=lambda x: x["total_clicks"] / x["total_displays"])
            .reset_index()
        )
        self.plt.figure(figsize=(10, 5))
        self.sns.lineplot(data=temporal, x="date", y="weighted_ctr")
        self.plt.title("Daily Weighted CTR Trend")
        self.plt.xlabel("Date")
        self.plt.ylabel("Weighted CTR")
        self._save_and_close("temporal_ctr_trend.png")
        created.append("temporal_ctr_trend.png")

        corr_cols = [
            "displays",
            "cost",
            "clicks",
            "revenue",
            "post_click_conversions",
            "post_click_sales_amount",
            "ctr",
            "conversion_rate",
            "roi",
        ]
        corr = df[corr_cols].corr(numeric_only=True)
        self.plt.figure(figsize=(9, 7))
        self.sns.heatmap(corr, cmap="crest", annot=True, fmt=".2f", square=False)
        self.plt.title("Correlation Heatmap")
        self._save_and_close("correlation_heatmap.png")
        created.append("correlation_heatmap.png")

        top_opportunities = opportunity_df.head(10).copy()
        self.plt.figure(figsize=(10, 5))
        self.sns.barplot(
            data=top_opportunities,
            x="estimated_revenue_uplift",
            y="setup_label",
            hue="priority_band",
            dodge=False,
        )
        self.plt.title("Top Opportunity Setups by Estimated Revenue Uplift")
        self.plt.xlabel("Estimated revenue uplift")
        self.plt.ylabel("Campaign setup")
        self.plt.legend(title="Priority")
        self._save_and_close("top_opportunities.png")
        created.append("top_opportunities.png")

        return created


class ModelTrainer:
    """Train candidate models and select the best performer."""

    def __init__(self, random_state: int = 42, test_size: float = 0.2) -> None:
        self.random_state = random_state
        self.test_size = test_size
        self.best_model_name: str | None = None
        self.best_pipeline: Pipeline | None = None
        self.feature_columns = [
            "campaign_number",
            "user_engagement",
            "banner",
            "placement",
            "month",
            "day_of_week",
            "week_of_month",
            "is_month_end",
            "log_displays",
        ]
        self.categorical_features = [
            "campaign_number",
            "user_engagement",
            "banner",
            "placement",
            "month",
            "day_of_week",
        ]
        self.numeric_features = ["week_of_month", "is_month_end", "log_displays"]

    def _build_preprocessor(self) -> ColumnTransformer:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        return ColumnTransformer(
            transformers=[
                ("categorical", categorical_pipeline, self.categorical_features),
                ("numeric", numeric_pipeline, self.numeric_features),
            ]
        )

    def train_and_evaluate(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        X = df[self.feature_columns]
        y = df["ctr"]

        X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
            X,
            y,
            df.index,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        models: dict[str, Any] = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1,
            ),
            "Gradient Boosting": GradientBoostingRegressor(random_state=self.random_state),
        }

        metrics_records: list[dict[str, Any]] = []
        prediction_frames: list[pd.DataFrame] = []

        for name, model in models.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", self._build_preprocessor()),
                    ("model", model),
                ]
            )
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            predictions = np.clip(predictions, 0, None)

            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            r2 = r2_score(y_test, predictions)

            metrics_records.append(
                {
                    "model": name,
                    "mae": mae,
                    "rmse": rmse,
                    "r2": r2,
                }
            )

            prediction_frames.append(
                pd.DataFrame(
                    {
                        "row_index": test_idx,
                        "model": name,
                        "actual_ctr": y_test.values,
                        "predicted_ctr": predictions,
                    }
                )
            )

            if self.best_pipeline is None or rmse < min(x["rmse"] for x in metrics_records[:-1] or [{"rmse": np.inf}]):
                self.best_model_name = name
                self.best_pipeline = pipeline

        metrics_df = pd.DataFrame(metrics_records).sort_values(["rmse", "mae", "r2"], ascending=[True, True, False]).reset_index(drop=True)
        if self.best_model_name is None:
            self.best_model_name = metrics_df.iloc[0]["model"]
            best_model = models[self.best_model_name]
            self.best_pipeline = Pipeline(
                steps=[
                    ("preprocessor", self._build_preprocessor()),
                    ("model", best_model),
                ]
            ).fit(X_train, y_train)
        else:
            self.best_model_name = metrics_df.iloc[0]["model"]
            self.best_pipeline = Pipeline(
                steps=[
                    ("preprocessor", self._build_preprocessor()),
                    ("model", models[self.best_model_name]),
                ]
            ).fit(X_train, y_train)

        return metrics_df, pd.concat(prediction_frames, ignore_index=True)

    def fit_best_on_full_data(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.best_pipeline is None:
            raise RuntimeError("Model must be trained before full-data scoring.")
        self.best_pipeline.fit(df[self.feature_columns], df["ctr"])
        scored = df.copy()
        scored["predicted_ctr"] = np.clip(self.best_pipeline.predict(df[self.feature_columns]), 0, None)
        return scored


class OpportunityEngine:
    """Rank campaign setups using predicted-vs-actual CTR gaps."""

    group_columns = ["campaign_number", "user_engagement", "banner", "placement"]

    def build_ranking(self, df: pd.DataFrame) -> pd.DataFrame:
        scored = df.copy()
        scored["ctr_gap"] = scored["predicted_ctr"] - scored["ctr"]
        scored["lost_clicks"] = np.maximum(scored["ctr_gap"], 0) * scored["displays"]

        default_rpc = float(
            scored.loc[scored["revenue_per_click"].notna(), "revenue_per_click"].median()
        )
        scored["estimated_revenue_uplift"] = scored["lost_clicks"] * scored["revenue_per_click"].fillna(default_rpc)

        grouped = (
            scored.groupby(self.group_columns, dropna=False)
            .agg(
                total_displays=("displays", "sum"),
                total_clicks=("clicks", "sum"),
                actual_ctr=("clicks", lambda s: s.sum()),
                weighted_predicted_clicks=("predicted_ctr", lambda s: float((s * scored.loc[s.index, "displays"]).sum())),
                avg_roi=("roi", "mean"),
                total_revenue=("revenue", "sum"),
                total_cost=("cost", "sum"),
                lost_clicks=("lost_clicks", "sum"),
                estimated_revenue_uplift=("estimated_revenue_uplift", "sum"),
            )
            .reset_index()
        )

        grouped["actual_ctr"] = grouped["actual_ctr"] / grouped["total_displays"]
        grouped["predicted_ctr"] = grouped["weighted_predicted_clicks"] / grouped["total_displays"]
        grouped["ctr_gap"] = grouped["predicted_ctr"] - grouped["actual_ctr"]

        uplift_q75 = grouped["estimated_revenue_uplift"].quantile(0.75)
        uplift_q90 = grouped["estimated_revenue_uplift"].quantile(0.90)

        grouped["priority_band"] = "Low Priority"
        grouped.loc[
            (grouped["estimated_revenue_uplift"] >= uplift_q75) & (grouped["lost_clicks"] > 0),
            "priority_band",
        ] = "Quick Wins"
        grouped.loc[
            (grouped["estimated_revenue_uplift"] >= uplift_q90) & (grouped["lost_clicks"] > 0),
            "priority_band",
        ] = "Big Upside"

        grouped["setup_label"] = grouped.apply(
            lambda row: f"{row['campaign_number']} | {row['user_engagement']} | {row['banner']} | {row['placement']}",
            axis=1,
        )
        grouped = grouped.sort_values(
            ["estimated_revenue_uplift", "lost_clicks", "ctr_gap"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
        return grouped


class HypothesisTester:
    """Run simple statistical tests aligned with the proposal."""

    def evaluate(self, df: pd.DataFrame, opportunities: pd.DataFrame) -> pd.DataFrame:
        records: list[dict[str, Any]] = []

        engagement_groups = [group["ctr"].values for _, group in df.groupby("user_engagement")]
        stat, p_value = kruskal(*engagement_groups)
        records.append(
            {
                "hypothesis": "H1a: CTR differs across user engagement levels.",
                "test": "Kruskal-Wallis",
                "statistic": stat,
                "p_value": p_value,
                "supported": bool(p_value < 0.05),
            }
        )

        placement_groups = [group["ctr"].values for _, group in df.groupby("placement")]
        stat, p_value = kruskal(*placement_groups)
        records.append(
            {
                "hypothesis": "H1b: CTR differs across placement groups.",
                "test": "Kruskal-Wallis",
                "statistic": stat,
                "p_value": p_value,
                "supported": bool(p_value < 0.05),
            }
        )

        top_display_cut = opportunities["total_displays"].quantile(0.75)
        high_display = opportunities.loc[
            opportunities["total_displays"] >= top_display_cut, "estimated_revenue_uplift"
        ]
        lower_display = opportunities.loc[
            opportunities["total_displays"] < top_display_cut, "estimated_revenue_uplift"
        ]
        stat, p_value = mannwhitneyu(high_display, lower_display, alternative="greater")
        records.append(
            {
                "hypothesis": "H2a: High-impression setups yield larger estimated revenue uplift opportunities.",
                "test": "Mann-Whitney U",
                "statistic": stat,
                "p_value": p_value,
                "supported": bool(p_value < 0.05),
            }
        )

        stat, p_value = spearmanr(opportunities["total_displays"], opportunities["estimated_revenue_uplift"])
        records.append(
            {
                "hypothesis": "H2b: Impression volume is positively associated with opportunity size.",
                "test": "Spearman correlation",
                "statistic": stat,
                "p_value": p_value,
                "supported": bool(p_value < 0.05 and stat > 0),
            }
        )

        return pd.DataFrame(records)


class ArtifactWriter:
    """Persist tables and a compact JSON summary for the report."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.table_dir = output_dir / "tables"
        self.table_dir.mkdir(parents=True, exist_ok=True)

    def write_tables(
        self,
        cleaned_df: pd.DataFrame,
        metrics_df: pd.DataFrame,
        predictions_df: pd.DataFrame,
        opportunities_df: pd.DataFrame,
        hypothesis_df: pd.DataFrame,
    ) -> None:
        cleaned_df.to_csv(self.table_dir / "cleaned_dataset.csv", index=False)
        metrics_df.to_csv(self.table_dir / "model_metrics.csv", index=False)
        predictions_df.to_csv(self.table_dir / "test_predictions.csv", index=False)
        opportunities_df.to_csv(self.table_dir / "opportunity_ranking.csv", index=False)
        hypothesis_df.to_csv(self.table_dir / "hypothesis_tests.csv", index=False)

    def write_summary(
        self,
        df: pd.DataFrame,
        audit: dict[str, Any],
        metrics_df: pd.DataFrame,
        opportunities_df: pd.DataFrame,
        hypothesis_df: pd.DataFrame,
        figure_files: list[str],
    ) -> None:
        best_model = metrics_df.iloc[0].to_dict()
        summary = {
            "data_audit": audit,
            "dataset_summary": {
                "rows_used": int(len(df)),
                "campaigns": int(df["campaign_number"].nunique()),
                "placements": int(df["placement"].nunique()),
                "banners": int(df["banner"].nunique()),
                "weighted_ctr": float(df["clicks"].sum() / df["displays"].sum()),
                "total_cost": float(df["cost"].sum()),
                "total_revenue": float(df["revenue"].sum()),
                "overall_roi": float((df["revenue"].sum() - df["cost"].sum()) / df["cost"].sum()),
            },
            "best_model": {
                "model": best_model["model"],
                "mae": float(best_model["mae"]),
                "rmse": float(best_model["rmse"]),
                "r2": float(best_model["r2"]),
            },
            "top_opportunities": opportunities_df.head(5)[
                [
                    "setup_label",
                    "priority_band",
                    "total_displays",
                    "actual_ctr",
                    "predicted_ctr",
                    "ctr_gap",
                    "estimated_revenue_uplift",
                ]
            ].to_dict(orient="records"),
            "hypotheses": hypothesis_df.to_dict(orient="records"),
            "figures": figure_files,
        }
        with (self.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)


class AdvertisingOpportunityPipeline:
    """End-to-end orchestration class used by the CLI entry point."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.retriever = DataRetriever(config.data_path)
        self.preprocessor = DataPreprocessor()
        self.engineer = FeatureEngineer()
        self.trainer = ModelTrainer(
            random_state=config.random_state,
            test_size=config.test_size,
        )
        self.opportunity_engine = OpportunityEngine()
        self.hypothesis_tester = HypothesisTester()
        self.writer = ArtifactWriter(config.output_dir)

    def run(self) -> dict[str, Any]:
        raw_df = self.retriever.load()
        cleaned_df, audit = self.preprocessor.clean(raw_df)
        featured_df = self.engineer.transform(cleaned_df)

        metrics_df, predictions_df = self.trainer.train_and_evaluate(featured_df)
        scored_df = self.trainer.fit_best_on_full_data(featured_df)
        opportunities_df = self.opportunity_engine.build_ranking(scored_df)
        hypothesis_df = self.hypothesis_tester.evaluate(featured_df, opportunities_df)

        visualizer = Visualizer(self.config.output_dir)
        figure_files = visualizer.create_figures(featured_df, opportunities_df)

        self.writer.write_tables(
            cleaned_df=featured_df,
            metrics_df=metrics_df,
            predictions_df=predictions_df,
            opportunities_df=opportunities_df,
            hypothesis_df=hypothesis_df,
        )
        self.writer.write_summary(
            df=featured_df,
            audit=audit,
            metrics_df=metrics_df,
            opportunities_df=opportunities_df,
            hypothesis_df=hypothesis_df,
            figure_files=figure_files,
        )

        return {
            "audit": audit,
            "metrics": metrics_df,
            "opportunities": opportunities_df,
            "hypotheses": hypothesis_df,
            "figures": figure_files,
        }
