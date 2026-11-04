class DQError(Exception):
    """An error caused by the user's input or data, safe to show in the UI."""

    status = 400

    def __init__(self, message: str, code: str = "invalid_request", details=None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details

    def to_dict(self):
        out = {"code": self.code, "message": self.message}
        if self.details is not None:
            out["details"] = self.details
        return out


class NotFound(DQError):
    status = 404

    def __init__(self, what: str, ident: str):
        super().__init__(f"{what} '{ident}' was not found.", code="not_found")


class ValidationFailed(DQError):
    status = 422

    def __init__(self, message: str, details=None):
        super().__init__(message, code="validation_failed", details=details)
