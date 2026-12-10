"""A hard evaluation cap so incomplete tables never become explanations."""
class WorkLimit(RuntimeError):
    pass


class Budget:
    def __init__(self, maximum):
        if type(maximum) is not int or maximum < 0:
            raise ValueError('maximum predictions must be nonnegative')
        self.maximum = maximum
        self.used = 0

    def score(self, model, row):
        if self.used >= self.maximum:
            raise WorkLimit('prediction budget exhausted')
        self.used += 1
        return model.predict_normalized(row)
