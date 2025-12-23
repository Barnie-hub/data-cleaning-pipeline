# Manufacturing Sensor Data Cleaning Pipeline

A modular, configurable Python pipeline for cleaning semiconductor manufacturing sensor data. Designed with QC technician principles for handling real-world manufacturing datasets with missing values, outliers, and sensor anomalies.

## Overview

This pipeline was developed for the [SECOM dataset](https://archive.ics.uci.edu/ml/datasets/SECOM) - a semiconductor manufacturing process dataset with 590 sensor features and known data quality challenges including:

- **High missingness**: Some sensors have >60% missing values (maintenance windows, sensor failures)
- **Outliers**: Equipment calibration issues and process excursions
- **Redundant features**: Highly correlated sensors measuring similar parameters
- **Constant columns**: Stuck or decommissioned sensors

## Features

- **Configurable missing value handling**: Drop high-missing columns, multiple imputation strategies (median, mean, KNN, forward-fill, interpolation)
- **Multiple outlier detection methods**: IQR, Z-score, MAD (Median Absolute Deviation), Isolation Forest
- **Flexible outlier treatment**: Flag, cap (winsorize), remove, or replace with median
- **Automatic feature type inference**: Identifies continuous, binary, categorical, proportion, and count features
- **Correlation analysis**: Detects redundant sensor pairs
- **Comprehensive validation**: Ensures data quality at each step
- **Detailed logging and reporting**: JSON reports, markdown summaries, execution logs

## Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Barnie-hub/data-cleaning-pipeline.git
cd data-cleaning-pipeline
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Dependencies

```
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
scipy>=1.10.0
matplotlib>=3.7.0
pytest>=7.0.0
```

## Quick Start

### Basic Usage

```python
from data_pipeline import ManufacturingDataPipeline, PipelineConfig
import pandas as pd

# Load your data
df = pd.read_csv("sensor_data.csv")

# Use default configuration
pipeline = ManufacturingDataPipeline()
cleaned_df = pipeline.fit_transform(df)
```

### One-Liner for Quick Cleaning

```python
from data_pipeline import quick_clean

cleaned_df = quick_clean(df, missing_threshold=0.6, outlier_method='mad')
```

### Custom Configuration

```python
from data_pipeline import (
    PipelineConfig, 
    MissingStrategy, 
    OutlierStrategy, 
    OutlierTreatment,
    ManufacturingDataPipeline
)

config = PipelineConfig(
    # Drop columns with >50% missing values
    missing_threshold=0.50,
    missing_strategy=MissingStrategy.MEDIAN,
    
    # Use MAD for outlier detection (robust to non-normal distributions)
    outlier_strategy=OutlierStrategy.MAD,
    mad_threshold=3.5,
    
    # Cap outliers instead of removing them
    outlier_treatment=OutlierTreatment.CAP,
    
    # Feature handling
    constant_threshold=0.99,
    correlation_threshold=0.95,
    
    # Logging
    log_level="INFO",
    log_file="pipeline.log"
)

pipeline = ManufacturingDataPipeline(config)
cleaned_df = pipeline.fit_transform(df)

# Get detailed report
report = pipeline.get_report()

# Save configuration for reproducibility
pipeline.save_config("my_config.json")
```

### Applying to New Data

```python
# Fit on training data
pipeline = ManufacturingDataPipeline(config)
pipeline.fit(train_df)

# Transform new data using fitted parameters
test_cleaned = pipeline.transform(test_df)
```

## Configuration Options

### Missing Value Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| `MEDIAN` | Replace with column median | Default choice, robust to outliers |
| `MEAN` | Replace with column mean | Normally distributed data |
| `KNN` | K-nearest neighbors imputation | Correlated sensors |
| `FORWARD_FILL` | Use last known value | Time-series with gradual drift |
| `INTERPOLATE` | Linear interpolation | Smooth continuous processes |

### Outlier Detection Methods

| Method | Description | Best For |
|--------|-------------|----------|
| `MAD` | Median Absolute Deviation | Non-normal distributions (recommended) |
| `IQR` | Interquartile Range | Classic QC approach |
| `ZSCORE` | Standard deviation from mean | Normal distributions |
| `ISOLATION_FOREST` | Multivariate anomaly detection | Complex interactions |

### Outlier Treatments

| Treatment | Description |
|-----------|-------------|
| `FLAG` | Add indicator columns, preserve original values |
| `CAP` | Winsorize to 1st/99th percentile bounds |
| `REMOVE` | Set to NaN for later imputation |
| `REPLACE_MEDIAN` | Replace with column median |

## Running the Demo

To see the pipeline in action with the SECOM dataset:

```bash
python secom_demo.py
```

This will:
1. Load the sample SECOM data
2. Perform data quality exploration
3. Compare different pipeline configurations
4. Run the recommended pipeline
5. Generate visualizations and reports

Output files will be saved to the `output/` directory.

## Running Tests

```bash
# Run all tests
pytest test_pipeline.py -v

# Run specific test class
pytest test_pipeline.py::TestOutlierDetection -v

# Run with coverage
pytest test_pipeline.py --cov=data_pipeline --cov-report=html
```

## Project Structure

```
data-cleaning-pipeline/
├── data_pipeline.py        # Main pipeline module
├── test_pipeline.py        # Unit tests
├── secom_demo.py           # Demonstration script
├── create_project.py       # Project scaffolding utility
├── requirements.txt        # Dependencies
├── README.md
├── data/
│   ├── secom_sample.csv        # Sample sensor data
│   └── secom_labels_sample.csv # Sample labels
└── output/
    ├── secom_cleaned.csv       # Cleaned dataset
    ├── pipeline_config.json    # Reproducible configuration
    ├── pipeline_report.json    # Detailed validation report
    ├── pipeline_run.log        # Execution log
    ├── data_quality_analysis.png
    └── CLEANING_REPORT.md      # Human-readable summary
```

## Pipeline Output

After running the pipeline, you get:

1. **Cleaned DataFrame**: No missing values, outliers handled, constant columns removed
2. **JSON Report**: Detailed metrics from each processing step
3. **Dropped Columns List**: Which columns were removed and why
4. **Feature Types**: Automatic classification of each feature
5. **Correlation Analysis**: Highly correlated feature pairs

## QC Technician Notes

### Why These Default Choices?

- **60% Missing Threshold**: Sensors with this much missing data are typically decommissioned or unreliable
- **MAD for Outliers**: Unlike Z-score, MAD isn't influenced by extreme values common in equipment failures
- **Capping vs Removal**: Preserves information about extreme conditions while limiting influence
- **Median Imputation**: Robust to sensor drift and remaining outliers

### Recommendations for Production

1. Monitor dropped columns - if critical sensors appear, investigate root cause
2. Review outlier bounds periodically as process conditions change
3. Consider time-series imputation for temporal patterns
4. Use correlation analysis to identify redundant sensors for cost savings

## API Reference

### PipelineConfig

```python
@dataclass
class PipelineConfig:
    missing_threshold: float = 0.60
    missing_strategy: MissingStrategy = MissingStrategy.MEDIAN
    knn_neighbors: int = 5
    outlier_strategy: OutlierStrategy = OutlierStrategy.MAD
    outlier_treatment: OutlierTreatment = OutlierTreatment.CAP
    iqr_multiplier: float = 1.5
    zscore_threshold: float = 3.0
    mad_threshold: float = 3.5
    isolation_contamination: float = 0.05
    constant_threshold: float = 0.99
    low_variance_threshold: float = 0.01
    correlation_threshold: float = 0.95
    require_positive: List[str] = field(default_factory=list)
    valid_ranges: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    log_level: str = "INFO"
    log_file: Optional[str] = None
```

### ManufacturingDataPipeline

| Method | Description |
|--------|-------------|
| `fit(df)` | Learn parameters from training data |
| `transform(df)` | Apply fitted pipeline to data |
| `fit_transform(df)` | Fit and transform in one step |
| `get_report()` | Get detailed validation report |
| `save_config(path)` | Save configuration to JSON |
| `load_config(path)` | Load pipeline from saved config |

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- SECOM Dataset: McCann, M. & Johnston, A. (2008). UCI Machine Learning Repository
- Inspired by real-world semiconductor manufacturing QC practices

## Contact

Your Name - sjbarnha@gmail.com

Project Link: https://github.com/Barnie-hub/data-cleaning-pipeline
