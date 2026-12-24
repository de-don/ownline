"""Phone numbers that may be dialled."""
import re


def normalise(number: str) -> str:
    """The number as tel: needs it, or ValueError. Short (emergency, premium) numbers are refused."""
    if re.search(r"[^\d+\s()\-.]", number):
        raise ValueError(f"not a phone number: {number!r}")
    digits = re.sub(r"[^\d+]", "", number)
    if not re.fullmatch(r"\+?\d{7,15}", digits):
        raise ValueError(f"not a full phone number (7-15 digits, short numbers are refused): {number!r}")
    return digits
