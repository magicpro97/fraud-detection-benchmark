# Test suite for fraud detection benchmark

This directory contains unit tests for the fraud detection benchmark project.

## Running Tests

### Run all tests:
```bash
python -m pytest tests/ -v
```

### Run specific test file:
```bash
python -m pytest tests/test_utils.py -v
python -m pytest tests/test_config.py -v
python -m pytest tests/test_validators.py -v
```

### Run with coverage:
```bash
python -m pytest tests/ --cov=src --cov-report=html
```

### Run specific test:
```bash
python -m pytest tests/test_utils.py::TestSetSeed::test_set_seed_numpy -v
```

## Test Structure

- `test_utils.py` - Tests for utility functions (set_seed, etc.)
- `test_config.py` - Tests for configuration management
- `test_validators.py` - Tests for data validation
- `__init__.py` - Test initialization

## Adding New Tests

1. Create a new test file: `test_<module>.py`
2. Import pytest and the module to test
3. Create test classes with `Test` prefix
4. Create test methods with `test_` prefix
5. Use assertions to verify behavior

Example:
```python
import pytest
from src.my_module import my_function

class TestMyFunction:
    def test_basic_case(self):
        result = my_function(42)
        assert result == expected_value
```

## Test Coverage

Run coverage report:
```bash
python -m pytest tests/ --cov=src --cov-report=term-missing
```

## Requirements

Install test dependencies:
```bash
pip install pytest pytest-cov
```
