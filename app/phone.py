import phonenumbers

# Every tenant's phone numbers are parsed against this default region so a
# lead can type a number in local format (e.g. "0558849383") instead of full
# E.164 — libphonenumber uses the region to supply the country code and
# strip the national trunk prefix correctly. Add an entry here for every
# tenant this service talks to; falls back to DEFAULT_REGION_FALLBACK for
# any tenant not listed.
TENANT_DEFAULT_REGIONS = {
    "tutoringclub": "AE",
}
DEFAULT_REGION_FALLBACK = "AE"


def normalize_phone_number(phone_number: str, tenant_name: str) -> str:
    """Parses a phone number as given by a lead — local or already
    international — and returns it as a full E.164 string
    (+<countrycode><number>), which is what mpa-app's phone validation rule
    (propaganistas/laravel-phone) requires for students/parents. Raises
    ValueError if it can't be parsed as a valid number for the tenant's
    region, so callers can report a clean failure instead of forwarding a
    number mpa-app will just reject anyway."""
    region = TENANT_DEFAULT_REGIONS.get(tenant_name, DEFAULT_REGION_FALLBACK)

    try:
        parsed = phonenumbers.parse(phone_number, region)
    except phonenumbers.NumberParseException as exc:
        raise ValueError(f"could not parse phone number {phone_number!r}: {exc}") from exc

    if not phonenumbers.is_valid_number(parsed):
        raise ValueError(f"{phone_number!r} is not a valid phone number for region {region!r}")

    return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
