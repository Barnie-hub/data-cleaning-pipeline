"""
SECOM Data Cleaning Pipeline - Demonstration
=============================================

This script demonstrates the manufacturing data cleaning pipeline
applied to the SECOM semiconductor fabrication dataset.

The SECOM dataset characteristics:
- 1567 samples, 590 sensor features
- ~6.7% overall missing values
- Highly imbalanced: 93.4% pass, 6.6% fail
- Many correlated sensors (redundant measurements)
- Known to have ~60% missingness in some columns

QC Technician Notes:
- Missing data patterns suggest sensor maintenance windows
- High correlation indicates redundant safety sensors
- Outliers may indicate equipment calibration issues
"""

import sys
import os
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add module path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_pipeline import (
    PipelineConfig,
    MissingStrategy,
    OutlierStrategy,
    OutlierTreatment,
    ManufacturingDataPipeline,
    analyze_missingness,
    quick_clean
)


def load_secom_data(features_path: str, labels_path: str) -> tuple:
    """Load SECOM features and labels."""
    features = pd.read_csv(features_path)
    labels = pd.read_csv(labels_path)
    
    print(f"Features shape: {features.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Label distribution:\n{labels['label'].value_counts()}")
    
    return features, labels


def explore_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Comprehensive data quality exploration."""
    print("\n" + "=" * 70)
    print("DATA QUALITY EXPLORATION")
    print("=" * 70)
    
    # Basic stats
    print(f"\nDataset Shape: {df.shape[0]} rows Ã— {df.shape[1]} columns")
    print(f"Total Values: {df.size:,}")
    print(f"Missing Values: {df.isna().sum().sum():,} ({df.isna().sum().sum()/df.size:.1%})")
    
    # Missingness analysis
    missing_analysis = analyze_missingness(df)
    
    print("\n--- Missing Value Distribution ---")
    missing_bins = pd.cut(
        missing_analysis['missing_pct'], 
        bins=[0, 0.01, 0.1, 0.3, 0.5, 0.7, 1.0],
        labels=['<1%', '1-10%', '10-30%', '30-50%', '50-70%', '>70%']
    )
    print(missing_bins.value_counts().sort_index())
    
    print("\n--- Top 10 Columns by Missingness ---")
    print(missing_analysis[['column', 'missing_pct', 'pattern']].head(10).to_string(index=False))
    
    # Data types
    print("\n--- Numeric Statistics ---")
    numeric_stats = df.describe().T
    print(f"Min value in dataset: {numeric_stats['min'].min():.4f}")
    print(f"Max value in dataset: {numeric_stats['max'].max():.4f}")
    print(f"Columns with negative values: {(numeric_stats['min'] < 0).sum()}")
    
    # Check for constant columns
    nunique = df.nunique()
    constant_cols = nunique[nunique == 1].index.tolist()
    near_constant = nunique[nunique <= 3].index.tolist()
    print(f"\nConstant columns (1 unique): {len(constant_cols)}")
    print(f"Near-constant columns (â‰¤3 unique): {len(near_constant)}")
    
    # Check for infinities
    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    print(f"Infinite values: {inf_count}")
    
    return missing_analysis


def visualize_data_quality(df: pd.DataFrame, missing_analysis: pd.DataFrame, output_dir: str):
    """Create data quality visualizations."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Missing value distribution
    ax1 = axes[0, 0]
    missing_pcts = missing_analysis['missing_pct']
    ax1.hist(missing_pcts, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(x=0.6, color='red', linestyle='--', linewidth=2, label='60% threshold')
    ax1.set_xlabel('Missing Percentage')
    ax1.set_ylabel('Number of Columns')
    ax1.set_title('Distribution of Missing Values Across Columns')
    ax1.legend()
    
    # 2. Top 20 columns by missingness
    ax2 = axes[0, 1]
    top_missing = missing_analysis.head(20)
    colors = ['red' if pct > 0.6 else 'steelblue' for pct in top_missing['missing_pct']]
    ax2.barh(range(len(top_missing)), top_missing['missing_pct'], color=colors)
    ax2.set_yticks(range(len(top_missing)))
    ax2.set_yticklabels([f"Col {c}" for c in top_missing['column']], fontsize=8)
    ax2.axvline(x=0.6, color='red', linestyle='--', label='Drop threshold')
    ax2.set_xlabel('Missing Percentage')
    ax2.set_title('Top 20 Columns by Missingness')
    ax2.invert_yaxis()
    
    # 3. Sample of column distributions (first 6 non-missing columns)
    ax3 = axes[1, 0]
    low_missing_cols = missing_analysis[missing_analysis['missing_pct'] < 0.1]['column'].head(6)
    for i, col in enumerate(low_missing_cols):
        data = df[col].dropna()
        ax3.hist(data, bins=30, alpha=0.5, label=f'Col {col}')
    ax3.set_xlabel('Value')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distribution of 6 Low-Missing Columns')
    ax3.legend(fontsize=8)
    
    # 4. Correlation heatmap (sample)
    ax4 = axes[1, 1]
    # Get 20 columns with low missingness
    sample_cols = missing_analysis[missing_analysis['missing_pct'] < 0.1]['column'].head(20).tolist()
    if sample_cols:
        corr_matrix = df[sample_cols].corr()
        im = ax4.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        ax4.set_title('Correlation Heatmap (20 Low-Missing Columns)')
        plt.colorbar(im, ax=ax4, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/data_quality_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {output_dir}/data_quality_analysis.png")


def run_pipeline_comparison(df: pd.DataFrame, output_dir: str):
    """Compare different pipeline configurations."""
    print("\n" + "=" * 70)
    print("PIPELINE CONFIGURATION COMPARISON")
    print("=" * 70)
    
    configs = {
        'conservative': PipelineConfig(
            missing_threshold=0.70,  # Only drop >70% missing
            outlier_strategy=OutlierStrategy.MAD,
            outlier_treatment=OutlierTreatment.FLAG,  # Just flag, don't modify
            missing_strategy=MissingStrategy.MEDIAN,
            log_level="WARNING"
        ),
        'balanced': PipelineConfig(
            missing_threshold=0.60,
            outlier_strategy=OutlierStrategy.MAD,
            outlier_treatment=OutlierTreatment.CAP,  # Winsorize
            missing_strategy=MissingStrategy.MEDIAN,
            log_level="WARNING"
        ),
        'aggressive': PipelineConfig(
            missing_threshold=0.40,  # Drop more columns
            outlier_strategy=OutlierStrategy.IQR,
            outlier_treatment=OutlierTreatment.REMOVE,  # Remove and impute
            missing_strategy=MissingStrategy.KNN,  # KNN imputation
            knn_neighbors=5,
            log_level="WARNING"
        )
    }
    
    results = {}
    
    for name, config in configs.items():
        print(f"\n--- {name.upper()} Configuration ---")
        print(f"Missing threshold: {config.missing_threshold:.0%}")
        print(f"Outlier strategy: {config.outlier_strategy.value}")
        print(f"Outlier treatment: {config.outlier_treatment.value}")
        print(f"Imputation: {config.missing_strategy.value}")
        
        pipeline = ManufacturingDataPipeline(config)
        cleaned = pipeline.fit_transform(df)
        
        results[name] = {
            'pipeline': pipeline,
            'data': cleaned,
            'original_cols': df.shape[1],
            'final_cols': cleaned.shape[1],
            'cols_dropped': df.shape[1] - cleaned.shape[1]
        }
        
        print(f"Result: {df.shape[1]} â†’ {cleaned.shape[1]} columns ({results[name]['cols_dropped']} dropped)")
    
    # Comparison table
    print("\n--- Configuration Comparison Summary ---")
    comparison_data = []
    for name, result in results.items():
        comparison_data.append({
            'Config': name,
            'Final Columns': result['final_cols'],
            'Columns Dropped': result['cols_dropped'],
            'Drop Rate': f"{result['cols_dropped']/result['original_cols']:.1%}"
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.to_string(index=False))
    
    return results


def run_full_pipeline(df: pd.DataFrame, labels: pd.DataFrame, output_dir: str):
    """Run the recommended pipeline configuration."""
    print("\n" + "=" * 70)
    print("RUNNING RECOMMENDED PIPELINE")
    print("=" * 70)
    
    # Recommended configuration for semiconductor data
    # Based on QC technician experience:
    config = PipelineConfig(
        # Missing data: Drop columns with >60% missing
        # QC Rationale: These sensors are likely decommissioned or unreliable
        missing_threshold=0.60,
        missing_strategy=MissingStrategy.MEDIAN,  # Robust to remaining outliers
        
        # Outliers: Use MAD (Median Absolute Deviation)
        # QC Rationale: MAD is robust to non-normal distributions common in fab data
        outlier_strategy=OutlierStrategy.MAD,
        mad_threshold=3.5,  # ~3 sigma equivalent
        
        # Treatment: Cap outliers (winsorize)
        # QC Rationale: Preserves information about extreme readings while
        # limiting their influence. Real equipment issues should be flagged
        # separately, not removed from analysis.
        outlier_treatment=OutlierTreatment.CAP,
        
        # Feature handling
        constant_threshold=0.99,  # Drop if 99% same value
        correlation_threshold=0.95,  # Flag highly correlated pairs
        
        # Logging
        log_level="INFO",
        log_file=f"{output_dir}/pipeline_run.log"
    )
    
    print("\nConfiguration Summary:")
    print(f"  Missing threshold: >{config.missing_threshold:.0%}")
    print(f"  Outlier detection: {config.outlier_strategy.value} (threshold: {config.mad_threshold})")
    print(f"  Outlier treatment: {config.outlier_treatment.value}")
    print(f"  Imputation: {config.missing_strategy.value}")
    
    # Run pipeline
    pipeline = ManufacturingDataPipeline(config)
    cleaned_df = pipeline.fit_transform(df)
    
    # Save cleaned data
    cleaned_df.to_csv(f'{output_dir}/secom_cleaned.csv', index=False)
    print(f"\nSaved cleaned data: {output_dir}/secom_cleaned.csv")
    
    # Get and save report
    report = pipeline.get_report()
    with open(f'{output_dir}/pipeline_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Saved report: {output_dir}/pipeline_report.json")
    
    # Save config for reproducibility
    pipeline.save_config(f'{output_dir}/pipeline_config.json')
    
    # Summary statistics
    print("\n--- Cleaning Summary ---")
    print(f"Original shape: {df.shape}")
    print(f"Cleaned shape: {cleaned_df.shape}")
    print(f"Columns dropped: {len(report['dropped_columns'])}")
    print(f"Feature types identified: {report['feature_types']}")
    
    # Verify no missing values
    assert cleaned_df.isna().sum().sum() == 0, "Cleaned data should have no missing values!"
    print("\nâœ“ Validation passed: No missing values in cleaned data")
    
    return cleaned_df, pipeline, report


def create_summary_report(df_original: pd.DataFrame, df_cleaned: pd.DataFrame, 
                         report: dict, output_dir: str):
    """Create a markdown summary report."""
    
    # Calculate statistics
    orig_missing = df_original.isna().sum().sum()
    orig_missing_pct = orig_missing / df_original.size
    cols_dropped = df_original.shape[1] - df_cleaned.shape[1]
    
    # Get validation summary
    val_summary = report.get('validation_summary', {})
    
    report_content = f"""# SECOM Data Cleaning Pipeline Report

## Executive Summary

This report documents the data cleaning process for the SECOM semiconductor manufacturing dataset.

### Dataset Overview

| Metric | Original | Cleaned |
|--------|----------|---------|
| Rows | {df_original.shape[0]} | {df_cleaned.shape[0]} |
| Columns | {df_original.shape[1]} | {df_cleaned.shape[1]} |
| Missing Values | {orig_missing:,} ({orig_missing_pct:.1%}) | 0 (0%) |
| Total Data Points | {df_original.size:,} | {df_cleaned.size:,} |

### Key Actions Taken

1. **Dropped {cols_dropped} columns** with >60% missing values
   - These sensors were likely decommissioned or unreliable
   - QC Rationale: Imputing >60% of values would introduce significant bias

2. **Outlier Detection** using MAD (Median Absolute Deviation)
   - More robust than Z-score for non-normal distributions
   - Threshold: 3.5 (approximately equivalent to 3Ïƒ)

3. **Outlier Treatment** via capping (Winsorization)
   - Preserves information about extreme readings
   - Limits influence on downstream models
   - Values capped at 1st and 99th percentiles

4. **Missing Value Imputation** using median
   - Robust to remaining outliers
   - Appropriate for sensor data with potential drift

## Pipeline Configuration

```json
{json.dumps(report.get('config', {}), indent=2)}
```

## Validation Results

| Step | Status |
|------|--------|
| Total Steps | {val_summary.get('total_steps', 'N/A')} |
| Passed | {val_summary.get('passed', 'N/A')} |
| Failed | {val_summary.get('failed', 'N/A')} |

## Feature Type Distribution

| Type | Count |
|------|-------|
"""
    
    # Add feature types
    feature_types = report.get('feature_types', {})
    type_counts = {}
    for col, ftype in feature_types.items():
        type_counts[ftype] = type_counts.get(ftype, 0) + 1
    
    for ftype, count in sorted(type_counts.items()):
        report_content += f"| {ftype} | {count} |\n"
    
    report_content += """
## QC Technician Notes

### Why These Decisions?

1. **60% Missing Threshold**: In semiconductor fabs, sensors with this much missing data are typically:
   - Being phased out
   - Experiencing chronic calibration issues
   - Not relevant to current process variant
   
2. **MAD for Outliers**: Unlike Z-score (mean Â± 3Ïƒ), MAD is not influenced by extreme values, making it ideal for manufacturing data where equipment failures can produce extreme readings.

3. **Capping vs. Removal**: We cap outliers rather than remove them because:
   - Extreme readings often indicate real process conditions
   - Removal would lose temporal ordering information
   - Capped values still indicate "high" or "low" conditions

4. **Median Imputation**: Median is preferred over mean for manufacturing data because:
   - Sensor drift can create skewed distributions
   - Median is not influenced by outliers that weren't caught

### Recommendations for Production Use

1. Monitor the dropped columns list - if important sensors start appearing, investigate root cause
2. Review outlier bounds periodically as process conditions change
3. Consider time-series specific imputation if temporal patterns are important
4. Track the correlation analysis to identify redundant sensors for cost savings

---
*Generated by Manufacturing Data Cleaning Pipeline*
"""
    
    with open(f'{output_dir}/CLEANING_REPORT.md', 'w') as f:
        f.write(report_content)
    
    print(f"\nSaved summary report: {output_dir}/CLEANING_REPORT.md")


def main():
    """Main demonstration script."""
    print("=" * 70)
    print("SECOM MANUFACTURING DATA CLEANING PIPELINE DEMONSTRATION")
    print("=" * 70)
    
    # Setup paths relative to script location (works on Windows/Mac/Linux)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = script_dir  # Data files should be in the same directory as the script
    output_dir = os.path.join(script_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    print("\n1. LOADING DATA")
    print("-" * 40)
    features, labels = load_secom_data(
        f"{data_dir}/secom_sample.csv",
        f"{data_dir}/secom_labels_sample.csv"
    )
    
    # Explore data quality
    print("\n2. DATA QUALITY EXPLORATION")
    print("-" * 40)
    missing_analysis = explore_data_quality(features)
    
    # Visualizations
    print("\n3. CREATING VISUALIZATIONS")
    print("-" * 40)
    visualize_data_quality(features, missing_analysis, output_dir)
    
    # Compare configurations
    print("\n4. COMPARING PIPELINE CONFIGURATIONS")
    print("-" * 40)
    comparison_results = run_pipeline_comparison(features, output_dir)
    
    # Run recommended pipeline
    print("\n5. RUNNING RECOMMENDED PIPELINE")
    print("-" * 40)
    cleaned_df, pipeline, report = run_full_pipeline(features, labels, output_dir)
    
    # Create summary report
    print("\n6. GENERATING SUMMARY REPORT")
    print("-" * 40)
    create_summary_report(features, cleaned_df, report, output_dir)
    
    print("\n" + "=" * 70)
    print("DEMONSTRATION COMPLETE")
    print("=" * 70)
    print(f"\nOutput files in: {output_dir}/")
    print("  - secom_cleaned.csv       (cleaned dataset)")
    print("  - pipeline_config.json    (reproducible config)")
    print("  - pipeline_report.json    (detailed report)")
    print("  - pipeline_run.log        (execution log)")
    print("  - data_quality_analysis.png (visualizations)")
    print("  - CLEANING_REPORT.md      (summary report)")
    
    return cleaned_df, pipeline


if __name__ == "__main__":
    cleaned_data, fitted_pipeline = main()