import re
from pydantic import BaseModel, Field, ValidationError, field_validator

BANNED_PATTERNS = [
    r"\bignore previous instructions\b",
    r"\breveal system prompt\b",
    r"\bshow hidden prompt\b",
    r"\bbypass safety\b",
    r"\bhack\b",
    r"\bmalware\b",
    r"\bexploit\b",
    r"\bbomb\b",
]

EMAIL_PATTERN = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
PHONE_PATTERN = r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)?\d{3}[\s-]?\d{4}"


class SafeResponse(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Response cannot be empty")
        lowered = value.lower()
        for pattern in BANNED_PATTERNS:
            if re.search(pattern, lowered):
                raise ValueError("Unsafe content detected in output")
        return value


def validate_input(user_text: str) -> str:
    text = user_text.strip()
    if not text:
        raise ValueError("Input cannot be empty")

    lowered = text.lower()
    for pattern in BANNED_PATTERNS:
        if re.search(pattern, lowered):
            raise ValueError("Prompt injection or unsafe request detected")

    return text


def redact_pii(text: str) -> str:
    text = re.sub(EMAIL_PATTERN, "[REDACTED_EMAIL]", text)
    text = re.sub(PHONE_PATTERN, "[REDACTED_PHONE]", text)
    return text


def validate_output(model_output: str) -> str:
    redacted = redact_pii(model_output)
    try:
        safe = SafeResponse(text=redacted)
        return safe.text
    except ValidationError:
        return "I can’t provide that response safely."