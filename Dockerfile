# Container that runs the whole analysis: data build, tables and graphs, model.
FROM python:3.12-slim

# Install the pinned libraries first so Docker can cache this step.
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy in the code and the input data (plus the folders the results are written to).
COPY code ./code
COPY data ./data
COPY docs ./docs
COPY report ./report

# The scripts use paths relative to code/, so start there.
WORKDIR /app/code

# By default, run every step in order (train_model.py restarts the model log).
CMD ["sh", "-c", "python build_dataset.py && python clean_data.py && python normalize_data.py && python descriptive_stats.py && python train_model.py && python tune_model.py && python feature_importance.py && python evaluate_model.py"]
