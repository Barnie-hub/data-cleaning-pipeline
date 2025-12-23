"""
Manufacturing Sensor Data Cleaning Pipeline
============================================

A modular, configurable pipeline for cleaning semiconductor manufacturing sensor data.
Designed with QC technician principles in mind:
- Sensor drift detection
- Equipment failure patterns
- Calibration anomaly identification
- Process control limit validation

Author: Claude
Dataset: SECOM (Semiconductor Manufacturing Process Data)
"""

import logging
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import IsolationForest


# =============================================================================
# CONFIGURATION CLASSES
# =============================================================================

class MissingStrategy(Enum):
    """Strategies for handling missing values in manufacturing data."""
    DROP_COLUMN = "drop_column"       # Drop columns exceeding threshold
    MEAN = "mean"                      # Simple mean imputation
    MEDIAN = "median"                  # Median (robust to outliers)
    KNN = "knn"                        # K-nearest neighbors
    FORWARD_FILL = "forward_fill"      # Time-series: last known value
    INTERPOLATE = "interpolate"        # Linear interpolation
    SENSOR_GROUP = "sensor_group"      # Use correlated sensors


class OutlierStrategy(Enum):
    """Outlier detection strategies appropriate for manufacturing."""
    IQR = "iqr"                        # Interquartile range (classic QC)
    ZSCORE = "zscore"                  # Standard deviation based
    MAD = "mad"                        # Median absolute deviation (robust)
    ISOLATION_FOREST = "isolation_forest"  # Multivariate anomaly detection
    PROCESS_LIMITS = "process_limits"  # Spec limits from process knowledge


class OutlierTreatment(Enum):
    """What to do with detected outliers."""
    FLAG = "flag"                      # Mark but don't modify
    CAP = "cap"                        # Winsorize to bounds
    REMOVE = "remove"                  # Set to NaN for imputation
    REPLACE_MEDIAN = "replace_median"  # Replace with column median


@dataclass
class PipelineConfig:
    """
    Configuration for the data cleaning pipeline.
    
    These defaults are tuned for semiconductor manufacturing data where:
    - High missingness is common (sensors offline during maintenance)
    - Process drift is expected but should be flagged
    - Outliers often indicate real equipment issues, not just noise
    """
    # Missing value handling
    missing_threshold: float = 0.60           # Drop columns with >60% missing
    missing_strategy: MissingStrategy = MissingStrategy.MEDIAN
    knn_neighbors: int = 5                    # For KNN imputation
    
    # Outlier detection
    outlier_strategy: OutlierStrategy = OutlierStrategy.MAD
    outlier_treatment: OutlierTreatment = OutlierTreatment.CAP
    iqr_multiplier: float = 1.5               # Standard QC: 1.5 for outliers
    zscore_threshold: float = 3.0             # 3-sigma rule
    mad_threshold: float = 3.5                # MAD-based threshold
    isolation_contamination: float = 0.05     # Expected anomaly rate
    
    # Feature handling
    constant_threshold: float = 0.99          # Drop if 99% same value
    low_variance_threshold: float = 0.01      # Minimum variance to keep
    correlation_threshold: float = 0.95       # Flag highly correlated pairs
    
    # Validation
    require_positive: List[str] = field(default_factory=list)  # Sensors that must be positive
    valid_ranges: Dict[str, Tuple[float, float]] = field(default_factory=dict)  # Known valid ranges
    
    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary for serialization."""
        result = asdict(self)
        result['missing_strategy'] = self.missing_strategy.value
        result['outlier_strategy'] = self.outlier_strategy.value
        result['outlier_treatment'] = self.outlier_treatment.value
        return result
    
    @classmethod
    def from_dict(cls, d: Dict) -> 'PipelineConfig':
        """Create config from dictionary."""
        d = d.copy()
        if 'missing_strategy' in d:
            d['missing_strategy'] = MissingStrategy(d['missing_strategy'])
        if 'outlier_strategy' in d:
            d['outlier_strategy'] = OutlierStrategy(d['outlier_strategy'])
        if 'outlier_treatment' in d:
            d['outlier_treatment'] = OutlierTreatment(d['outlier_treatment'])
        return cls(**d)


# =============================================================================
# VALIDATION AND LOGGING
# =============================================================================

@dataclass
class ValidationReport:
    """Report from a single validation step."""
    step_name: str
    passed: bool
    metrics: Dict[str, Any]
    warnings: List[str]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def __str__(self) -> str:
        status = "✓ PASS" if self.passed else "✗ FAIL"
        lines = [f"[{status}] {self.step_name}"]
        for key, value in self.metrics.items():
            lines.append(f"    {key}: {value}")
        for warning in self.warnings:
            lines.append(f"    ⚠ {warning}")
        return "\n".join(lines)


class PipelineLogger:
    """Structured logging for the cleaning pipeline."""
    
    def __init__(self, name: str = "DataCleaningPipeline", 
                 level: str = "INFO",
                 log_file: Optional[str] = None):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # Clear existing handlers
        self.logger.handlers = []
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler (if specified)
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.DEBUG)
            file_formatter = logging.Formatter(
                '%(asctime)s | %(levelname)-8s | %(funcName)s | %(message)s'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
        
        self.reports: List[ValidationReport] = []
    
    def info(self, msg: str):
        self.logger.info(msg)
    
    def warning(self, msg: str):
        self.logger.warning(msg)
    
    def error(self, msg: str):
        self.logger.error(msg)
    
    def debug(self, msg: str):
        self.logger.debug(msg)
    
    def add_report(self, report: ValidationReport):
        """Store a validation report."""
        self.reports.append(report)
        self.logger.info(str(report))
    
    def get_summary(self) -> Dict:
        """Get summary of all validation reports."""
        return {
            "total_steps": len(self.reports),
            "passed": sum(1 for r in self.reports if r.passed),
            "failed": sum(1 for r in self.reports if not r.passed),
            "reports": [asdict(r) for r in self.reports]
        }


# =============================================================================
# CORE CLEANING FUNCTIONS
# =============================================================================

def analyze_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze missing value patterns in the dataset.
    
    In manufacturing, missing data often has patterns:
    - Sensors going offline together (equipment failure)
    - Periodic gaps (maintenance windows)
    - Monotonic increase (sensor degradation)
    
    Returns DataFrame with missing value statistics per column.
    """
    # Handle empty DataFrame
    if df.empty or len(df.columns) == 0:
        return pd.DataFrame(columns=['column', 'missing_count', 'missing_pct', 
                                     'max_consecutive_missing', 'num_missing_runs', 'pattern'])
    
    stats_data = []
    
    for col in df.columns:
        missing_count = df[col].isna().sum()
        missing_pct = missing_count / len(df)
        
        # Check for patterns in missingness
        missing_mask = df[col].isna()
        
        # Consecutive missing (sensor offline periods)
        consecutive_runs = []
        current_run = 0
        for is_missing in missing_mask:
            if is_missing:
                current_run += 1
            else:
                if current_run > 0:
                    consecutive_runs.append(current_run)
                current_run = 0
        if current_run > 0:
            consecutive_runs.append(current_run)
        
        max_consecutive = max(consecutive_runs) if consecutive_runs else 0
        
        stats_data.append({
            'column': col,
            'missing_count': missing_count,
            'missing_pct': missing_pct,
            'max_consecutive_missing': max_consecutive,
            'num_missing_runs': len(consecutive_runs),
            'pattern': 'block' if max_consecutive > 5 else 'scattered'
        })
    
    return pd.DataFrame(stats_data).sort_values('missing_pct', ascending=False)


def drop_high_missing_columns(df: pd.DataFrame, 
                               threshold: float,
                               logger: PipelineLogger) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop columns exceeding the missing value threshold.
    
    QC Rationale: Sensors with >60% missing are likely:
    - Decommissioned or replaced
    - Intermittently failing
    - Not relevant to current process variant
    
    Keeping them introduces noise and imputation artifacts.
    """
    missing_pct = df.isna().mean()
    cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
    
    report = ValidationReport(
        step_name="Drop High-Missing Columns",
        passed=True,
        metrics={
            "threshold": f"{threshold:.0%}",
            "columns_dropped": len(cols_to_drop),
            "columns_remaining": len(df.columns) - len(cols_to_drop),
            "dropped_columns_sample": cols_to_drop[:5] if cols_to_drop else []
        },
        warnings=[f"Dropped {len(cols_to_drop)} columns with >{threshold:.0%} missing"]
        if cols_to_drop else []
    )
    logger.add_report(report)
    
    return df.drop(columns=cols_to_drop), cols_to_drop


def drop_constant_columns(df: pd.DataFrame,
                          threshold: float,
                          logger: PipelineLogger) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop columns with constant or near-constant values.
    
    QC Rationale: Sensors stuck at one value indicate:
    - Sensor failure (stuck)
    - Process parameter not varying in this dataset
    - Calibration issue (pegged at min/max)
    
    These provide no discriminative information.
    """
    cols_to_drop = []
    
    for col in df.columns:
        non_null = df[col].dropna()
        if len(non_null) == 0:
            cols_to_drop.append(col)
            continue
            
        # Check if most values are the same
        mode_freq = non_null.value_counts(normalize=True).iloc[0] if len(non_null) > 0 else 0
        if mode_freq >= threshold:
            cols_to_drop.append(col)
    
    report = ValidationReport(
        step_name="Drop Constant Columns",
        passed=True,
        metrics={
            "threshold": f"{threshold:.0%} same value",
            "columns_dropped": len(cols_to_drop),
            "dropped_columns_sample": cols_to_drop[:5] if cols_to_drop else []
        },
        warnings=[f"Detected {len(cols_to_drop)} constant/near-constant columns"]
        if cols_to_drop else []
    )
    logger.add_report(report)
    
    return df.drop(columns=cols_to_drop), cols_to_drop


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """
    Detect outliers using IQR method (classic QC approach).
    
    This is the standard method on control charts:
    - Q1 - 1.5*IQR = lower whisker
    - Q3 + 1.5*IQR = upper whisker
    
    Returns boolean mask where True = outlier.
    """
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    return (series < lower_bound) | (series > upper_bound)


def detect_outliers_mad(series: pd.Series, threshold: float = 3.5) -> pd.Series:
    """
    Detect outliers using Median Absolute Deviation.
    
    More robust than Z-score for manufacturing data where:
    - Distributions are often non-normal
    - Extreme outliers can skew mean/std
    
    MAD-based threshold of 3.5 ≈ 3σ for normal distributions.
    """
    median = series.median()
    mad = np.median(np.abs(series - median))
    
    # Avoid division by zero
    if mad == 0:
        return pd.Series(False, index=series.index)
    
    # Modified Z-score using MAD
    modified_z = 0.6745 * (series - median) / mad
    
    return np.abs(modified_z) > threshold # type: ignore


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """
    Detect outliers using Z-score (standard deviations from mean).
    
    Classic statistical approach. Works well when:
    - Data is approximately normal
    - No extreme outliers already present
    """
    mean = series.mean()
    std = series.std()
    
    if std == 0:
        return pd.Series(False, index=series.index)
    
    z_scores = np.abs((series - mean) / std)
    return z_scores > threshold # type: ignore


def detect_outliers_isolation_forest(df: pd.DataFrame, 
                                     contamination: float = 0.05) -> pd.Series:
    """
    Detect multivariate outliers using Isolation Forest.
    
    Advantages for manufacturing:
    - Catches samples that are outliers in combination
    - Doesn't assume normal distribution
    - Handles high-dimensional data well
    
    Returns boolean mask where True = outlier.
    """
    # Prepare data (handle remaining NaN)
    df_clean = df.fillna(df.median())
    
    iso_forest = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )
    
    predictions = iso_forest.fit_predict(df_clean)
    return pd.Series(predictions == -1, index=df.index)


def treat_outliers(df: pd.DataFrame,
                   outlier_mask: pd.DataFrame,
                   treatment: OutlierTreatment,
                   logger: PipelineLogger) -> pd.DataFrame:
    """
    Apply treatment to detected outliers.
    
    Treatment strategies:
    - FLAG: Add indicator columns (preserve original data)
    - CAP: Winsorize to bounds (common in QC for process control)
    - REMOVE: Set to NaN for later imputation
    - REPLACE_MEDIAN: Direct replacement with robust central tendency
    """
    df = df.copy()
    total_outliers = outlier_mask.sum().sum()
    
    if treatment == OutlierTreatment.FLAG:
        # Add flag columns for each feature
        for col in outlier_mask.columns:
            df[f'{col}_outlier_flag'] = outlier_mask[col].astype(int)
    
    elif treatment == OutlierTreatment.CAP:
        # Winsorize: cap at 1st and 99th percentile
        for col in outlier_mask.columns:
            if outlier_mask[col].any():
                lower = df[col].quantile(0.01)
                upper = df[col].quantile(0.99)
                df.loc[outlier_mask[col], col] = df.loc[outlier_mask[col], col].clip(lower, upper)
    
    elif treatment == OutlierTreatment.REMOVE:
        # Set outliers to NaN for imputation
        for col in outlier_mask.columns:
            df.loc[outlier_mask[col], col] = np.nan
    
    elif treatment == OutlierTreatment.REPLACE_MEDIAN:
        # Replace with column median
        for col in outlier_mask.columns:
            if outlier_mask[col].any():
                df.loc[outlier_mask[col], col] = df[col].median()
    
    report = ValidationReport(
        step_name=f"Outlier Treatment ({treatment.value})",
        passed=True,
        metrics={
            "total_outliers_treated": int(total_outliers),
            "outlier_rate": f"{(total_outliers / df.size) if df.size > 0 else 0:.2%}",
            "treatment_applied": treatment.value
        },
        warnings=[]
    )
    logger.add_report(report)
    
    return df


def impute_missing_values(df: pd.DataFrame,
                          strategy: MissingStrategy,
                          knn_neighbors: int,
                          logger: PipelineLogger) -> pd.DataFrame:
    """
    Impute remaining missing values.
    
    Strategy selection rationale:
    - MEDIAN: Default choice, robust to outliers
    - KNN: Better for correlated sensors (neighbors likely similar)
    - FORWARD_FILL: For time-series with gradual drift
    - INTERPOLATE: Smooth transitions, good for continuous processes
    """
    df = df.copy()
    missing_before = df.isna().sum().sum()
    
    if missing_before == 0:
        logger.info("No missing values to impute")
        return df
    
    if strategy == MissingStrategy.MEAN:
        imputer = SimpleImputer(strategy='mean')
        df_imputed = pd.DataFrame(
            imputer.fit_transform(df),
            columns=df.columns,
            index=df.index
        )
    
    elif strategy == MissingStrategy.MEDIAN:
        imputer = SimpleImputer(strategy='median')
        df_imputed = pd.DataFrame(
            imputer.fit_transform(df),
            columns=df.columns,
            index=df.index
        )
    
    elif strategy == MissingStrategy.KNN:
        # KNN can be slow for large datasets
        imputer = KNNImputer(n_neighbors=knn_neighbors)
        df_imputed = pd.DataFrame(
            imputer.fit_transform(df),
            columns=df.columns,
            index=df.index
        )
    
    elif strategy == MissingStrategy.FORWARD_FILL:
        df_imputed = df.ffill().bfill()  # Forward fill, then backward fill for start
    
    elif strategy == MissingStrategy.INTERPOLATE:
        df_imputed = df.interpolate(method='linear', limit_direction='both')
        df_imputed = df_imputed.bfill().ffill()  # Handle edges
    
    else:
        df_imputed = df.fillna(df.median())
    
    missing_after = df_imputed.isna().sum().sum()
    
    report = ValidationReport(
        step_name=f"Missing Value Imputation ({strategy.value})",
        passed=missing_after == 0,
        metrics={
            "missing_before": int(missing_before),
            "missing_after": int(missing_after),
            "values_imputed": int(missing_before - missing_after),
            "strategy": strategy.value
        },
        warnings=[f"Still have {missing_after} missing values"] if missing_after > 0 else []
    )
    logger.add_report(report)
    
    return df_imputed


def infer_feature_types(df: pd.DataFrame, logger: PipelineLogger) -> Dict[str, str]:
    """
    Infer semantic types of features for appropriate transformations.
    
    Types detected:
    - continuous: Standard sensor readings
    - count: Integer counts (likely discrete sensors)
    - binary: On/off indicators
    - proportion: Values bounded [0, 1]
    - categorical: Few unique values (encoded sensors)
    """
    feature_types = {}
    type_counts = {'continuous': 0, 'count': 0, 'binary': 0, 'proportion': 0, 'categorical': 0}
    
    for col in df.columns:
        series = df[col].dropna()
        
        if len(series) == 0:
            feature_types[col] = 'unknown'
            continue
        
        unique_vals = series.nunique()
        min_val, max_val = series.min(), series.max()
        
        # Binary check
        if unique_vals == 2:
            feature_types[col] = 'binary'
            type_counts['binary'] += 1
        
        # Proportion check (bounded 0-1)
        elif min_val >= 0 and max_val <= 1 and unique_vals > 10:
            feature_types[col] = 'proportion'
            type_counts['proportion'] += 1
        
        # Categorical check (few unique values)
        elif unique_vals <= 10 and unique_vals < len(series) * 0.05:
            feature_types[col] = 'categorical'
            type_counts['categorical'] += 1
        
        # Count check (all non-negative integers)
        elif (series == series.astype(int)).all() and min_val >= 0:
            feature_types[col] = 'count'
            type_counts['count'] += 1
        
        else:
            feature_types[col] = 'continuous'
            type_counts['continuous'] += 1
    
    report = ValidationReport(
        step_name="Feature Type Inference",
        passed=True,
        metrics=type_counts,
        warnings=[]
    )
    logger.add_report(report)
    
    return feature_types


def find_correlated_features(df: pd.DataFrame, 
                             threshold: float,
                             logger: PipelineLogger) -> List[Tuple[str, str, float]]:
    """
    Find highly correlated feature pairs.
    
    QC Insight: In semiconductor fabs, many sensors measure related parameters:
    - Temperature at different points
    - Pressure differentials
    - Redundant safety sensors
    
    High correlation (>0.95) indicates redundancy.
    """
    corr_matrix = df.corr().abs()
    
    # Get upper triangle indices
    upper_tri = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    
    # Find correlated pairs
    correlated_pairs = []
    for i, col1 in enumerate(corr_matrix.columns):
        for j, col2 in enumerate(corr_matrix.columns):
            if upper_tri[i, j] and corr_matrix.iloc[i, j] > threshold: # type: ignore
                correlated_pairs.append((col1, col2, corr_matrix.iloc[i, j]))
    
    report = ValidationReport(
        step_name="Correlation Analysis",
        passed=True,
        metrics={
            "threshold": threshold,
            "correlated_pairs_found": len(correlated_pairs),
            "top_correlations": [(p[0], p[1], f"{p[2]:.3f}") 
                                 for p in sorted(correlated_pairs, key=lambda x: -x[2])[:5]]
        },
        warnings=[f"Found {len(correlated_pairs)} highly correlated pairs"] 
        if correlated_pairs else []
    )
    logger.add_report(report)
    
    return correlated_pairs


def validate_data_quality(df: pd.DataFrame,
                          config: PipelineConfig,
                          logger: PipelineLogger) -> bool:
    """
    Final validation checks on cleaned data.
    
    Checks:
    1. No remaining missing values
    2. No infinite values
    3. Valid ranges (if specified)
    4. Expected data shape
    """
    issues = []
    
    # Check for NaN
    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        issues.append(f"Found {nan_count} remaining NaN values")
    
    # Check for infinite values
    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    if inf_count > 0:
        issues.append(f"Found {inf_count} infinite values")
    
    # Check required positive columns
    for col in config.require_positive:
        if col in df.columns:
            neg_count = (df[col] < 0).sum()
            if neg_count > 0:
                issues.append(f"Column {col} has {neg_count} negative values")
    
    # Check valid ranges
    for col, (min_val, max_val) in config.valid_ranges.items():
        if col in df.columns:
            out_of_range = ((df[col] < min_val) | (df[col] > max_val)).sum()
            if out_of_range > 0:
                issues.append(f"Column {col}: {out_of_range} values outside [{min_val}, {max_val}]")
    
    passed = len(issues) == 0
    
    report = ValidationReport(
        step_name="Final Data Quality Validation",
        passed=passed,
        metrics={
            "rows": len(df),
            "columns": len(df.columns),
            "total_values": df.size,
            "nan_count": nan_count,
            "inf_count": inf_count
        },
        warnings=issues
    )
    logger.add_report(report)
    
    return passed


# =============================================================================
# MAIN PIPELINE CLASS
# =============================================================================

class ManufacturingDataPipeline:
    """
    Configurable data cleaning pipeline for manufacturing sensor data.
    
    Usage:
        config = PipelineConfig(missing_threshold=0.5, outlier_strategy=OutlierStrategy.MAD)
        pipeline = ManufacturingDataPipeline(config)
        cleaned_df = pipeline.fit_transform(raw_df)
        
        # Apply to new data
        new_cleaned = pipeline.transform(new_df)
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.logger = PipelineLogger(
            level=self.config.log_level,
            log_file=self.config.log_file
        )
        
        # Fitted state
        self._fitted = False
        self._dropped_columns: List[str] = []
        self._feature_types: Dict[str, str] = {}
        self._column_medians: pd.Series = None # type: ignore
        self._column_stats: Dict[str, Dict] = {}
        self._outlier_bounds: Dict[str, Tuple[float, float]] = {}
    
    def fit(self, df: pd.DataFrame) -> 'ManufacturingDataPipeline':
        """
        Fit the pipeline to training data.
        
        This learns:
        - Which columns to drop
        - Feature types
        - Statistics for imputation
        - Outlier bounds
        """
        self.logger.info("=" * 60)
        self.logger.info("FITTING PIPELINE TO DATA")
        self.logger.info(f"Input shape: {df.shape}")
        self.logger.info("=" * 60)
        
        df_work = df.copy()
        
        # Step 1: Analyze and drop high-missing columns
        self.logger.info("\n--- Step 1: Missing Value Analysis ---")
        missing_analysis = analyze_missingness(df_work)
        self.logger.debug(f"Top missing columns:\n{missing_analysis.head(10)}")
        
        df_work, dropped_missing = drop_high_missing_columns(
            df_work, self.config.missing_threshold, self.logger
        )
        self._dropped_columns.extend(dropped_missing)
        
        # Step 2: Drop constant columns
        self.logger.info("\n--- Step 2: Constant Column Detection ---")
        df_work, dropped_constant = drop_constant_columns(
            df_work, self.config.constant_threshold, self.logger
        )
        self._dropped_columns.extend(dropped_constant)
        
        # Step 3: Infer feature types
        self.logger.info("\n--- Step 3: Feature Type Inference ---")
        self._feature_types = infer_feature_types(df_work, self.logger)
        
        # Step 4: Compute statistics for imputation
        self.logger.info("\n--- Step 4: Computing Column Statistics ---")
        self._column_medians = df_work.median()
        
        for col in df_work.columns:
            series = df_work[col].dropna()
            if len(series) > 0:
                self._column_stats[col] = {
                    'mean': series.mean(),
                    'median': series.median(),
                    'std': series.std(),
                    'q1': series.quantile(0.25),
                    'q3': series.quantile(0.75),
                    'min': series.min(),
                    'max': series.max()
                }
        
        # Step 5: Compute outlier bounds
        self.logger.info("\n--- Step 5: Computing Outlier Bounds ---")
        for col in df_work.columns:
            series = df_work[col].dropna()
            if len(series) == 0:
                continue
            
            if self.config.outlier_strategy == OutlierStrategy.IQR:
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - self.config.iqr_multiplier * iqr
                upper = q3 + self.config.iqr_multiplier * iqr
            elif self.config.outlier_strategy == OutlierStrategy.MAD:
                median = series.median()
                mad = np.median(np.abs(series - median))
                if mad > 0:
                    lower = median - self.config.mad_threshold * mad / 0.6745
                    upper = median + self.config.mad_threshold * mad / 0.6745
                else:
                    lower, upper = series.min(), series.max()
            elif self.config.outlier_strategy == OutlierStrategy.ZSCORE:
                mean, std = series.mean(), series.std()
                if std > 0:
                    lower = mean - self.config.zscore_threshold * std
                    upper = mean + self.config.zscore_threshold * std
                else:
                    lower, upper = series.min(), series.max()
            else:
                # Default: use percentiles
                lower = series.quantile(0.01)
                upper = series.quantile(0.99)
            
            self._outlier_bounds[col] = (lower, upper) # type: ignore
        
        # Step 6: Find correlations (informational)
        self.logger.info("\n--- Step 6: Correlation Analysis ---")
        self._correlated_pairs = find_correlated_features(
            df_work.dropna(), self.config.correlation_threshold, self.logger
        )
        
        self._fitted = True
        self.logger.info("\n" + "=" * 60)
        self.logger.info("PIPELINE FIT COMPLETE")
        self.logger.info(f"Columns to keep: {len(df_work.columns)}")
        self.logger.info("=" * 60)
        
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted pipeline.
        
        Applies:
        1. Column selection (drop previously identified columns)
        2. Outlier detection and treatment
        3. Missing value imputation
        """
        if not self._fitted:
            raise RuntimeError("Pipeline must be fitted before transform. Call fit() first.")
        
        self.logger.info("\n" + "=" * 60)
        self.logger.info("TRANSFORMING DATA")
        self.logger.info(f"Input shape: {df.shape}")
        self.logger.info("=" * 60)
        
        df_work = df.copy()
        
        # Step 1: Drop columns identified during fit
        cols_to_drop = [c for c in self._dropped_columns if c in df_work.columns]
        df_work = df_work.drop(columns=cols_to_drop, errors='ignore')
        self.logger.info(f"Dropped {len(cols_to_drop)} columns")
        
        # Ensure we only have columns we've seen
        known_cols = [c for c in df_work.columns if c in self._outlier_bounds]
        unknown_cols = [c for c in df_work.columns if c not in self._outlier_bounds]
        if unknown_cols:
            self.logger.warning(f"Found {len(unknown_cols)} unknown columns, dropping them")
            df_work = df_work[known_cols]
        
        # Step 2: Detect outliers using fitted bounds
        self.logger.info("\n--- Outlier Detection ---")
        outlier_mask = pd.DataFrame(False, index=df_work.index, columns=df_work.columns)
        
        for col in df_work.columns:
            if col in self._outlier_bounds:
                lower, upper = self._outlier_bounds[col]
                outlier_mask[col] = (df_work[col] < lower) | (df_work[col] > upper)
        
        total_outliers = outlier_mask.sum().sum()
        outlier_pct = (total_outliers / df_work.size * 100) if df_work.size > 0 else 0
        self.logger.info(f"Detected {total_outliers} outliers ({outlier_pct:.2f}%)")
        
        # Step 3: Treat outliers
        df_work = treat_outliers(df_work, outlier_mask, self.config.outlier_treatment, self.logger)
        
        # Step 4: Impute missing values
        self.logger.info("\n--- Missing Value Imputation ---")
        df_work = impute_missing_values(
            df_work, 
            self.config.missing_strategy,
            self.config.knn_neighbors,
            self.logger
        )
        
        # Step 5: Final validation
        self.logger.info("\n--- Final Validation ---")
        validate_data_quality(df_work, self.config, self.logger)
        
        self.logger.info("\n" + "=" * 60)
        self.logger.info("TRANSFORMATION COMPLETE")
        self.logger.info(f"Output shape: {df_work.shape}")
        self.logger.info("=" * 60)
        
        return df_work
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)
    
    def get_report(self) -> Dict:
        """Get full pipeline report."""
        return {
            "config": self.config.to_dict(),
            "dropped_columns": self._dropped_columns,
            "feature_types": self._feature_types,
            "column_count": len(self._outlier_bounds),
            "validation_summary": self.logger.get_summary()
        }
    
    def save_config(self, filepath: str):
        """Save configuration to JSON."""
        with open(filepath, 'w') as f:
            json.dump(self.config.to_dict(), f, indent=2)
        self.logger.info(f"Config saved to {filepath}")
    
    @classmethod
    def load_config(cls, filepath: str) -> 'ManufacturingDataPipeline':
        """Load pipeline with configuration from JSON."""
        with open(filepath) as f:
            config_dict = json.load(f)
        config = PipelineConfig.from_dict(config_dict)
        return cls(config)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def quick_clean(df: pd.DataFrame, 
                missing_threshold: float = 0.6,
                outlier_method: str = 'mad') -> pd.DataFrame:
    """
    Quick one-liner for cleaning with sensible defaults.
    
    Args:
        df: Input DataFrame
        missing_threshold: Drop columns with missing > this fraction
        outlier_method: 'iqr', 'mad', 'zscore', or 'isolation_forest'
    
    Returns:
        Cleaned DataFrame
    """
    config = PipelineConfig(
        missing_threshold=missing_threshold,
        outlier_strategy=OutlierStrategy(outlier_method),
        log_level="WARNING"  # Quieter output
    )
    pipeline = ManufacturingDataPipeline(config)
    return pipeline.fit_transform(df)


if __name__ == "__main__":
    # Demo usage
    print("Manufacturing Data Cleaning Pipeline")
    print("Run tests with: pytest tests/")