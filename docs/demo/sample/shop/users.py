def normalize_email(email):
    return email.strip().lower()


def clean_email_address(address):
    address = address.lower()
    address = address.strip()
    return address


def display_name(first, last):
    return f"{first.strip().title()} {last.strip().title()}"
