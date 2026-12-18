class TemporalDeadlineError(ValueError):
    """The inferred deadline cannot fit the grounded corrective sequence."""


class SafetyViolationException(Exception):
    def __init__(self, message, action):
        super().__init__(message)
        self.message = message
        self.action = action
