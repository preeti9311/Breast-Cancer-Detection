# Breast Cancer Detection AI

## Overview

This repository demonstrates a breast cancer detection project that combines machine learning, explainability, and a Streamlit web interface.

The project uses the scikit-learn breast cancer dataset and converts it into a reusable CSV file in `data/breast_cancer.csv`. The solution is designed to support model training, prediction, and model interpretability through explainability tools such as SHAP.

## Key Features

- Machine learning pipeline for breast cancer detection
- Dataset preparation using `src/load_data.py`
- Streamlit-based user interface for interactive prediction and exploration
- Support for explainability and model transparency

## Repository Structure

- `app.py` - Entry point for the Streamlit application
- `src/load_data.py` - Loads the breast cancer dataset and saves it to `data/breast_cancer.csv`
- `data/breast_cancer.csv` - Breast cancer dataset exported from scikit-learn
- `requirements.txt` - Python dependencies for ML, visualization, explainability, and Streamlit

## Installation

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Generate the dataset CSV if needed:

   ```bash
   python src/load_data.py
   ```

## Running the Streamlit App

Start the app with:

```bash
streamlit run app.py
```

Then open the URL displayed in the terminal, typically `http://localhost:8501`.

## Model Explainability

This project emphasizes explainability for machine learning predictions. With SHAP and visualization libraries, the goal is to make breast cancer risk predictions interpretable for data scientists and clinicians.

### Explainability goals

- Show feature importance for model decisions
- Provide transparent explanations for individual predictions
- Enable exploration of how input features influence the output

## Contributing

Contributions are welcome. To improve this repository, consider:

- Adding a complete training pipeline and model persistence
- Enhancing the Streamlit interface with prediction forms and charts
- Integrating SHAP visualizations for model explainability
- Documenting results and evaluation metrics

## License

This repository is provided for educational and demonstration purposes.
