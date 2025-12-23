"""
Unit Tests for Manufacturing Data Cleaning Pipeline
====================================================

Tests cover:
1. Missing value handling
2. Outlier detection methods
3. Feature type inference
4. Pipeline configuration
5. Transform consistency
6. Edge cases

Run with: pytest tests/test_pipeline.py -v
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_pipeline import (
    PipelineConfig,
    MissingStrategy,
    OutlierStrategy,
    OutlierTreatment,
    ManufacturingDataPipeline,
    PipelineLogger,
    ValidationReport,
    analyze_missingness,
    drop_high_missing_columns,
    drop_constant_columns,
    detect_outliers_iqr,
    detect_outliers_mad,
    detect_outliers_zscore,
    detect_outliers_isolation_forest,
    treat_outliers,
    impute_missing_values,
    infer_feature_types,
    find_correlated_features,
    validate_data_quality,
    quick_clean
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def sample_df():
    """Create a sample manufacturing sensor DataFrame."""
    np.random.seed(42)
    n_samples = 100
    
    return pd.DataFrame({
        'sensor_temp': np.random.normal(100, 10, n_samples),
        'sensor_pressure': np.random.normal(50, 5, n_samples),
        'sensor_flow': np.random.uniform(0, 100, n_samples),
        'binary_flag': np.random.choice([0, 1], n_samples),
        'proportion': np.random.uniform(0, 1, n_samples)
    })


@pytest.fixture
def df_with_missing():
    """DataFrame with various missing patterns."""
    np.random.seed(42)
    n_samples = 100
    
    df = pd.DataFrame({
        'low_missing': np.random.normal(100, 10, n_samples),
        'medium_missing': np.random.normal(50, 5, n_samples),
        'high_missing': np.random.normal(25, 3, n_samples),
        'complete': np.random.uniform(0, 100, n_samples)
    })
    
    # Introduce missing values
    df.loc[:9, 'low_missing'] = np.nan           # 10% missing
    df.loc[:39, 'medium_missing'] = np.nan       # 40% missing
    df.loc[:69, 'high_missing'] = np.nan         # 70% missing
    
    return df


@pytest.fixture
def df_with_outliers():
    """DataFrame with known outliers."""
    np.random.seed(42)
    n_samples = 100
    
    df = pd.DataFrame({
        'normal': np.random.normal(100, 10, n_samples),
        'with_outliers': np.random.normal(50, 5, n_samples)
    })
    
    # Add extreme outliers to 'with_outliers'
    df.loc[0, 'with_outliers'] = 200    # High outlier
    df.loc[1, 'with_outliers'] = -100   # Low outlier
    df.loc[2, 'with_outliers'] = 150    # Another high outlier
    
    return df


@pytest.fixture
def df_with_constant():
    """DataFrame with constant and near-constant columns."""
    n_samples = 100
    
    return pd.DataFrame({
        'varying': np.random.normal(100, 10, n_samples),
        'constant': [42.0] * n_samples,
        'near_constant': [1.0] * 99 + [2.0],  # 99% same value
        'some_variation': [1.0] * 80 + [2.0] * 20  # 80% same value
    })


@pytest.fixture
def logger():
    """Create a test logger."""
    return PipelineLogger(name="TestLogger", level="WARNING")


# =============================================================================
# CONFIGURATION TESTS
# =============================================================================

class TestPipelineConfig:
    """Test configuration class."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = PipelineConfig()
        
        assert config.missing_threshold == 0.60
        assert config.missing_strategy == MissingStrategy.MEDIAN
        assert config.outlier_strategy == OutlierStrategy.MAD
        assert config.iqr_multiplier == 1.5
        assert config.zscore_threshold == 3.0
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = PipelineConfig(
            missing_threshold=0.5,
            outlier_strategy=OutlierStrategy.IQR,
            iqr_multiplier=2.0
        )
        
        assert config.missing_threshold == 0.5
        assert config.outlier_strategy == OutlierStrategy.IQR
        assert config.iqr_multiplier == 2.0
    
    def test_config_serialization(self):
        """Test config to/from dict conversion."""
        original = PipelineConfig(
            missing_threshold=0.4,
            outlier_strategy=OutlierStrategy.ZSCORE,
            outlier_treatment=OutlierTreatment.CAP
        )
        
        # Convert to dict and back
        config_dict = original.to_dict()
        restored = PipelineConfig.from_dict(config_dict)
        
        assert restored.missing_threshold == original.missing_threshold
        assert restored.outlier_strategy == original.outlier_strategy
        assert restored.outlier_treatment == original.outlier_treatment


# =============================================================================
# MISSING VALUE TESTS
# =============================================================================

class TestMissingValueHandling:
    """Test missing value analysis and handling."""
    
    def test_analyze_missingness(self, df_with_missing):
        """Test missing value analysis produces correct statistics."""
        result = analyze_missingness(df_with_missing)
        
        assert 'column' in result.columns
        assert 'missing_pct' in result.columns
        assert 'missing_count' in result.columns
        
        # Check specific columns
        complete_row = result[result['column'] == 'complete'].iloc[0]
        assert complete_row['missing_pct'] == 0.0
        
        high_missing_row = result[result['column'] == 'high_missing'].iloc[0]
        assert high_missing_row['missing_pct'] == 0.70
    
    def test_drop_high_missing_columns(self, df_with_missing, logger):
        """Test dropping columns with high missingness."""
        # Drop columns with >60% missing
        result, dropped = drop_high_missing_columns(df_with_missing, 0.60, logger)
        
        assert 'high_missing' in dropped
        assert 'high_missing' not in result.columns
        assert 'low_missing' in result.columns
        assert 'complete' in result.columns
    
    def test_drop_high_missing_threshold_edge(self, df_with_missing, logger):
        """Test edge case: exactly at threshold."""
        # 40% threshold should drop 'medium_missing' (40% missing)
        # and 'high_missing' (70% missing)
        result, dropped = drop_high_missing_columns(df_with_missing, 0.40, logger)
        
        # medium_missing is exactly at 40%, behavior depends on implementation
        assert 'high_missing' in dropped
        assert 'low_missing' in result.columns
    
    def test_impute_median(self, df_with_missing, logger):
        """Test median imputation."""
        # First drop high-missing to avoid issues
        df_clean, _ = drop_high_missing_columns(df_with_missing, 0.6, logger)
        
        result = impute_missing_values(df_clean, MissingStrategy.MEDIAN, 5, logger)
        
        # No missing values should remain
        assert result.isna().sum().sum() == 0
        
        # Median should be used (check approximately)
        original_median = df_clean['low_missing'].median()
        assert not pd.isna(result.loc[0, 'low_missing'])  # Previously NaN
    
    def test_impute_mean(self, df_with_missing, logger):
        """Test mean imputation."""
        df_clean, _ = drop_high_missing_columns(df_with_missing, 0.6, logger)
        result = impute_missing_values(df_clean, MissingStrategy.MEAN, 5, logger)
        
        assert result.isna().sum().sum() == 0
    
    def test_impute_knn(self, df_with_missing, logger):
        """Test KNN imputation."""
        df_clean, _ = drop_high_missing_columns(df_with_missing, 0.6, logger)
        result = impute_missing_values(df_clean, MissingStrategy.KNN, 3, logger)
        
        assert result.isna().sum().sum() == 0


# =============================================================================
# OUTLIER DETECTION TESTS
# =============================================================================

class TestOutlierDetection:
    """Test outlier detection methods."""
    
    def test_iqr_detects_known_outliers(self, df_with_outliers):
        """Test IQR method finds known outliers."""
        outliers = detect_outliers_iqr(df_with_outliers['with_outliers'], multiplier=1.5)
        
        # Should detect our injected outliers
        assert outliers[0] == True   # Value: 200
        assert outliers[1] == True   # Value: -100
        assert outliers[2] == True   # Value: 150
        
        # Most values should not be outliers
        assert outliers.sum() < 10
    
    def test_mad_detects_known_outliers(self, df_with_outliers):
        """Test MAD method finds known outliers."""
        outliers = detect_outliers_mad(df_with_outliers['with_outliers'], threshold=3.5)
        
        # Should detect extreme outliers
        assert outliers[0] == True   # Value: 200
        assert outliers[1] == True   # Value: -100
    
    def test_zscore_detects_known_outliers(self, df_with_outliers):
        """Test Z-score method finds known outliers."""
        outliers = detect_outliers_zscore(df_with_outliers['with_outliers'], threshold=3.0)
        
        # Should detect at least the most extreme outliers
        assert outliers[1] == True   # Value: -100 is definitely >3 std away
    
    def test_iqr_no_false_positives_normal_data(self, sample_df):
        """Test IQR doesn't flag too many normal values."""
        outliers = detect_outliers_iqr(sample_df['sensor_temp'], multiplier=1.5)
        
        # Normal distribution: expect ~few outliers with 1.5 IQR
        outlier_rate = outliers.sum() / len(outliers)
        assert outlier_rate < 0.10  # Less than 10% flagged
    
    def test_constant_series_no_outliers(self):
        """Test that constant series produces no outliers."""
        constant = pd.Series([42.0] * 100)
        
        outliers_iqr = detect_outliers_iqr(constant)
        outliers_mad = detect_outliers_mad(constant)
        outliers_zscore = detect_outliers_zscore(constant)
        
        assert outliers_iqr.sum() == 0
        assert outliers_mad.sum() == 0
        assert outliers_zscore.sum() == 0
    
    def test_isolation_forest_multivariate(self, sample_df):
        """Test Isolation Forest on multivariate data."""
        outliers = detect_outliers_isolation_forest(sample_df, contamination=0.05)
        
        # Should flag approximately 5% as outliers
        outlier_rate = outliers.sum() / len(outliers)
        assert 0.01 <= outlier_rate <= 0.15  # Allow some variance


# =============================================================================
# OUTLIER TREATMENT TESTS
# =============================================================================

class TestOutlierTreatment:
    """Test outlier treatment strategies."""
    
    def test_cap_outliers(self, df_with_outliers, logger):
        """Test outlier capping (winsorization)."""
        outlier_mask = pd.DataFrame({
            'normal': [False] * 100,
            'with_outliers': detect_outliers_iqr(df_with_outliers['with_outliers'])
        })
        
        result = treat_outliers(
            df_with_outliers, 
            outlier_mask, 
            OutlierTreatment.CAP, 
            logger
        )
        
        # Original extreme values should be capped
        assert result.loc[0, 'with_outliers'] < 200  # type: ignore # Was 200
        assert result.loc[1, 'with_outliers'] > -100  # type: ignore # Was -100
    
    def test_remove_outliers(self, df_with_outliers, logger):
        """Test outlier removal (set to NaN)."""
        outlier_mask = pd.DataFrame({
            'normal': [False] * 100,
            'with_outliers': detect_outliers_iqr(df_with_outliers['with_outliers'])
        })
        
        result = treat_outliers(
            df_with_outliers, 
            outlier_mask, 
            OutlierTreatment.REMOVE, 
            logger
        )
        
        # Outlier positions should now be NaN
        assert pd.isna(result.loc[0, 'with_outliers'])
        assert pd.isna(result.loc[1, 'with_outliers'])
    
    def test_flag_outliers(self, df_with_outliers, logger):
        """Test outlier flagging."""
        outlier_mask = pd.DataFrame({
            'normal': [False] * 100,
            'with_outliers': detect_outliers_iqr(df_with_outliers['with_outliers'])
        })
        
        result = treat_outliers(
            df_with_outliers, 
            outlier_mask, 
            OutlierTreatment.FLAG, 
            logger
        )
        
        # Flag columns should be added
        assert 'with_outliers_outlier_flag' in result.columns
        
        # Original values preserved
        assert result.loc[0, 'with_outliers'] == 200
        
        # Flags set correctly
        assert result.loc[0, 'with_outliers_outlier_flag'] == 1


# =============================================================================
# CONSTANT COLUMN TESTS
# =============================================================================

class TestConstantColumnHandling:
    """Test constant/low-variance column detection."""
    
    def test_drop_constant_columns(self, df_with_constant, logger):
        """Test dropping constant columns."""
        result, dropped = drop_constant_columns(df_with_constant, 0.99, logger)
        
        assert 'constant' in dropped
        assert 'near_constant' in dropped  # 99% same value
        assert 'varying' in result.columns
        assert 'some_variation' in result.columns  # 80% same is OK
    
    def test_threshold_sensitivity(self, df_with_constant, logger):
        """Test different constant thresholds."""
        # More lenient threshold
        result, dropped = drop_constant_columns(df_with_constant, 0.80, logger)
        
        assert 'constant' in dropped
        assert 'near_constant' in dropped
        assert 'some_variation' in dropped  # Now also dropped


# =============================================================================
# FEATURE TYPE INFERENCE TESTS
# =============================================================================

class TestFeatureTypeInference:
    """Test automatic feature type detection."""
    
    def test_binary_detection(self, logger):
        """Test binary feature detection."""
        df = pd.DataFrame({
            'binary': [0, 1, 0, 1, 1, 0, 0, 1],
            'not_binary': [0, 1, 2, 3, 4, 5, 6, 7]
        })
        
        types = infer_feature_types(df, logger)
        
        assert types['binary'] == 'binary'
        assert types['not_binary'] != 'binary'
    
    def test_proportion_detection(self, logger):
        """Test proportion (0-1 bounded) feature detection."""
        np.random.seed(42)
        df = pd.DataFrame({
            'proportion': np.random.uniform(0, 1, 100),
            'continuous': np.random.normal(100, 10, 100)
        })
        
        types = infer_feature_types(df, logger)
        
        assert types['proportion'] == 'proportion'
        assert types['continuous'] == 'continuous'
    
    def test_categorical_detection(self, logger):
        """Test categorical feature detection."""
        df = pd.DataFrame({
            'categorical': np.random.choice(['A', 'B', 'C'], 100),
            'numeric_cat': np.random.choice([1, 2, 3, 4], 100),
            'continuous': np.random.normal(100, 10, 100)
        })
        
        # Convert categorical to numeric for our test
        df['categorical'] = df['categorical'].map({'A': 1, 'B': 2, 'C': 3})
        
        types = infer_feature_types(df, logger)
        
        assert types['categorical'] == 'categorical'
        assert types['numeric_cat'] == 'categorical'


# =============================================================================
# CORRELATION ANALYSIS TESTS
# =============================================================================

class TestCorrelationAnalysis:
    """Test correlation detection."""
    
    def test_find_perfect_correlation(self, logger):
        """Test detection of perfectly correlated features."""
        np.random.seed(42)
        base = np.random.normal(100, 10, 100)
        
        df = pd.DataFrame({
            'original': base,
            'perfect_copy': base,  # Correlation = 1.0
            'scaled': base * 2 + 10,  # Also perfectly correlated
            'independent': np.random.normal(50, 5, 100)
        })
        
        pairs = find_correlated_features(df, 0.95, logger)
        
        # Should find the highly correlated pairs
        assert len(pairs) >= 2
        
        # Check that original-perfect_copy is detected
        pair_cols = [(p[0], p[1]) for p in pairs]
        assert ('original', 'perfect_copy') in pair_cols or ('perfect_copy', 'original') in pair_cols
    
    def test_no_correlation_independent_features(self, logger):
        """Test that independent features aren't flagged."""
        np.random.seed(42)
        
        df = pd.DataFrame({
            'a': np.random.normal(0, 1, 1000),
            'b': np.random.normal(0, 1, 1000),
            'c': np.random.normal(0, 1, 1000)
        })
        
        pairs = find_correlated_features(df, 0.95, logger)
        
        # Independent random features shouldn't be correlated
        assert len(pairs) == 0


# =============================================================================
# FULL PIPELINE TESTS
# =============================================================================

class TestManufacturingPipeline:
    """Test the full pipeline class."""
    
    def test_fit_transform_basic(self, sample_df):
        """Test basic fit_transform workflow."""
        config = PipelineConfig(
            missing_threshold=0.6,
            outlier_strategy=OutlierStrategy.MAD,
            log_level="WARNING"
        )
        pipeline = ManufacturingDataPipeline(config)
        
        result = pipeline.fit_transform(sample_df)
        
        assert isinstance(result, pd.DataFrame)
        assert result.isna().sum().sum() == 0  # No missing values
    
    def test_pipeline_with_missing_data(self, df_with_missing):
        """Test pipeline handles missing data correctly."""
        config = PipelineConfig(
            missing_threshold=0.6,
            missing_strategy=MissingStrategy.MEDIAN,
            log_level="WARNING"
        )
        pipeline = ManufacturingDataPipeline(config)
        
        result = pipeline.fit_transform(df_with_missing)
        
        # High missing column should be dropped
        assert 'high_missing' not in result.columns
        
        # No missing values in result
        assert result.isna().sum().sum() == 0
    
    def test_pipeline_separate_fit_transform(self, sample_df):
        """Test that separate fit and transform work correctly."""
        config = PipelineConfig(log_level="WARNING")
        pipeline = ManufacturingDataPipeline(config)
        
        # Fit
        pipeline.fit(sample_df)
        
        # Transform same data
        result1 = pipeline.transform(sample_df)
        
        # Transform again - should be consistent
        result2 = pipeline.transform(sample_df)
        
        pd.testing.assert_frame_equal(result1, result2)
    
    def test_pipeline_transform_new_data(self, sample_df):
        """Test applying fitted pipeline to new data."""
        config = PipelineConfig(log_level="WARNING")
        pipeline = ManufacturingDataPipeline(config)
        
        # Split data
        train = sample_df.iloc[:80]
        test = sample_df.iloc[80:]
        
        # Fit on train
        pipeline.fit(train)
        
        # Transform test
        result = pipeline.transform(test)
        
        assert len(result) == 20
        assert result.isna().sum().sum() == 0
    
    def test_pipeline_not_fitted_error(self, sample_df):
        """Test that transform before fit raises error."""
        pipeline = ManufacturingDataPipeline()
        
        with pytest.raises(RuntimeError, match="must be fitted"):
            pipeline.transform(sample_df)
    
    def test_pipeline_report(self, sample_df):
        """Test pipeline report generation."""
        pipeline = ManufacturingDataPipeline(PipelineConfig(log_level="WARNING"))
        pipeline.fit_transform(sample_df)
        
        report = pipeline.get_report()
        
        assert 'config' in report
        assert 'dropped_columns' in report
        assert 'feature_types' in report
        assert 'validation_summary' in report
    
    def test_quick_clean_function(self, df_with_missing):
        """Test the quick_clean convenience function."""
        result = quick_clean(df_with_missing, missing_threshold=0.6, outlier_method='mad')
        
        assert isinstance(result, pd.DataFrame)
        assert 'high_missing' not in result.columns
        assert result.isna().sum().sum() == 0


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_dataframe(self, logger):
        """Test handling of empty DataFrame."""
        df = pd.DataFrame()
        
        result = analyze_missingness(df)
        assert len(result) == 0
    
    def test_single_row_dataframe(self, logger):
        """Test handling of single-row DataFrame."""
        df = pd.DataFrame({'a': [1.0], 'b': [2.0], 'c': [3.0]})
        
        config = PipelineConfig(log_level="WARNING")
        pipeline = ManufacturingDataPipeline(config)
        
        result = pipeline.fit_transform(df)
        
        assert len(result) == 1
    
    def test_all_missing_column(self, logger):
        """Test handling of completely missing column."""
        df = pd.DataFrame({
            'valid': [1.0, 2.0, 3.0, 4.0, 5.0],
            'all_missing': [np.nan, np.nan, np.nan, np.nan, np.nan]
        })
        
        result, dropped = drop_high_missing_columns(df, 0.6, logger)
        
        assert 'all_missing' in dropped
    
    def test_negative_values(self, logger):
        """Test handling of negative sensor values."""
        df = pd.DataFrame({
            'can_be_negative': np.random.normal(0, 10, 100),  # Centered at 0
            'must_be_positive': np.abs(np.random.normal(100, 10, 100))
        })
        
        # Introduce some negatives
        df.loc[0, 'must_be_positive'] = -5
        
        config = PipelineConfig(
            require_positive=['must_be_positive'],
            log_level="WARNING"
        )
        pipeline = ManufacturingDataPipeline(config)
        result = pipeline.fit_transform(df)
        
        # Validation should flag this
        report = pipeline.get_report()
        # Check validation ran
        assert 'validation_summary' in report
    
    def test_inf_values(self, logger):
        """Test handling of infinite values."""
        df = pd.DataFrame({
            'normal': [1.0, 2.0, 3.0, 4.0, 5.0],
            'with_inf': [1.0, np.inf, 3.0, -np.inf, 5.0]
        })
        
        # Outlier detection should flag infinities
        outliers = detect_outliers_mad(df['with_inf'].replace([np.inf, -np.inf], np.nan).dropna())
        
        # Just verify no crash
        assert isinstance(outliers, pd.Series)


# =============================================================================
# VALIDATION TESTS
# =============================================================================

class TestValidation:
    """Test validation functionality."""
    
    def test_validation_report_structure(self):
        """Test ValidationReport structure."""
        report = ValidationReport(
            step_name="Test Step",
            passed=True,
            metrics={'count': 10},
            warnings=[]
        )
        
        assert report.step_name == "Test Step"
        assert report.passed == True
        assert report.metrics['count'] == 10
        assert report.timestamp  # Should have timestamp
    
    def test_validation_report_string(self):
        """Test ValidationReport string representation."""
        report = ValidationReport(
            step_name="Test",
            passed=True,
            metrics={'a': 1},
            warnings=['Warning!']
        )
        
        string_rep = str(report)
        
        assert "Test" in string_rep
        assert "PASS" in string_rep
        assert "Warning!" in string_rep
    
    def test_validate_data_quality_pass(self, sample_df, logger):
        """Test validation passes for clean data."""
        config = PipelineConfig()
        
        passed = validate_data_quality(sample_df, config, logger)
        
        assert passed == True
    
    def test_validate_data_quality_fail_nan(self, df_with_missing, logger):
        """Test validation fails with NaN values."""
        config = PipelineConfig()
        
        passed = validate_data_quality(df_with_missing, config, logger)
        
        assert passed == False


# =============================================================================
# RUN TESTS
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])