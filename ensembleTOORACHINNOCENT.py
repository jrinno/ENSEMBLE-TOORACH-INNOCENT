from ensemble_methods import RandomForest, AdaBoost, GradientBoostingClassifier
import numpy as np

# Generate some data
X = np.random.randn(100, 10)
y = np.random.randint(0, 2, 100)

# Train a Random Forest
rf = RandomForest(n_estimators=50)
rf.fit(X, y)
predictions = rf.predict(X)

# Or combine multiple methods
from ensemble_methods import VotingClassifier

estimators = [
    ('rf', RandomForest(n_estimators=30)),
    ('ada', AdaBoost(n_estimators=30))
]
voting = VotingClassifier(estimators, voting='soft')
voting.fit(X, y)