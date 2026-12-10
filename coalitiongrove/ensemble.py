"""Sum weighted leaf scores in one documented additive output scale."""
from dataclasses import dataclass
from .paths import feature_indices, trace
from .values import number


@dataclass(frozen=True)
class Ensemble:
    schema: object
    trees: tuple
    offset: object = 0

    def __post_init__(self):
        trees = tuple((number(coefficient), root) for coefficient, root in self.trees)
        for _, root in trees:
            if any(i >= len(self.schema.names) for i in feature_indices(root)):
                raise ValueError('tree feature outside the schema')
        object.__setattr__(self, 'trees', trees)
        object.__setattr__(self, 'offset', number(self.offset))

    def predict_normalized(self, values):
        return self.offset + sum(weight * trace(root, values)[0] for weight, root in self.trees)

    def predict(self, values):
        return self.predict_normalized(self.schema.normalize(values))
