import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# Let's create a dummy dataset with 4 columns similar to movie dataset
np.random.seed(42)
data = {
    'revenue': np.random.exponential(scale=1e7, size=1000),
    'runtime': np.random.normal(loc=120, scale=30, size=1000),
    'vote_average': np.random.uniform(low=1, high=10, size=1000),
    'vote_count': np.random.randint(low=10, high=10000, size=1000)
}
df = pd.DataFrame(data)

# Scale them if needed
from sklearn.preprocessing import RobustScaler
scaler = RobustScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

# Train IsolationForest
model = IsolationForest(contamination=0.01, random_state=42)
model.fit(df_scaled)

# Let's see what predictions and scores we get for different inputs
test_inputs = [
    {'revenue': -0.04, 'runtime': 0.23, 'vote_average': 0.10, 'vote_count': 0.20},
    {'revenue': 100.0, 'runtime': 100.0, 'vote_average': 100.0, 'vote_count': 100.0},
    {'revenue': 0.0, 'runtime': 0.0, 'vote_average': 0.0, 'vote_count': 0.0},
    {'revenue': -100.0, 'runtime': -100.0, 'vote_average': -100.0, 'vote_count': -100.0}
]

for idx, inp in enumerate(test_inputs):
    X = pd.DataFrame([inp])
    # Predict and score
    score = model.score_samples(X)[0]
    pred = model.predict(X)[0]
    print(f"Input {idx}: score={score:.4f}, prediction={pred}")
