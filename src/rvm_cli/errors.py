class CliError(Exception):
    def __init__(self, code, message, *, retryable=False, hint=None, **details):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.hint = hint
        self.details = details


def invalid(message):
    return CliError("INVALID_INPUT", message)
