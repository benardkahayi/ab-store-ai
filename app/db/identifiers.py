"""Customer-facing references and phone-number normalization."""

import re
import secrets

# No 0/O or 1/I/L, so references are easy to read aloud or type from a phone.
REFERENCE_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
REFERENCE_LENGTH = 8

SOURCING_REFERENCE_PREFIX = "ABS"  # sourcing request
SUPPORT_REFERENCE_PREFIX = "ABH"   # human-support case


def new_reference(prefix: str) -> str:
    """Return an unguessable reference such as "ABS-7K3Q9MXP".

    31^8 (about 850 billion) combinations. Lookups also require the
    customer's phone number, so a reference alone reveals nothing.
    """
    code = "".join(secrets.choice(REFERENCE_ALPHABET) for _ in range(REFERENCE_LENGTH))
    return f"{prefix}-{code}"


def normalize_phone(raw: str) -> str:
    """Normalize a phone number to international format (E.164), e.g. "+255712345678".

    - Tanzanian local numbers: "0712 345 678" -> "+255712345678"
    - "255712345678" or "00255712345678" -> "+255712345678"
    - Foreign numbers must include their country code: "+254 712 345 678"
    """
    text = re.sub(r"[\s\-().]", "", str(raw))
    if text.startswith("00"):
        text = "+" + text[2:]

    if re.fullmatch(r"0[67]\d{8}", text):          # Tanzanian mobile, local format
        text = "+255" + text[1:]
    elif re.fullmatch(r"255[67]\d{8}", text):      # Tanzanian, missing "+"
        text = "+" + text

    if not re.fullmatch(r"\+[1-9]\d{7,14}", text):
        raise ValueError(
            "phone must be a Tanzanian number (e.g. 0712345678) "
            "or include a country code (e.g. +254712345678)"
        )
    return text
