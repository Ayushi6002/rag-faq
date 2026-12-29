"""Explicit mapping from source filenames to canonical product names."""

from pathlib import Path

FILENAME_TO_PRODUCT: dict[str, str] = {
    "cloudvault_faq.docx": "CloudVault",
    "cloudvault_user_guide_v3.pdf": "CloudVault",
    "greenfield_university_faq.docx": "Greenfield University",
    "homehub_faq.docx": "HomeHub",
    "homehub_setup_guide.pdf": "HomeHub",
    "payflow_developer_faq.docx": "PayFlow",
    "payflow_api_developer_guide.pdf": "PayFlow",
    "peopledesk_hr_faq.docx": "PeopleDesk",
    "peopledesk_employee_handbook_guide.pdf": "PeopleDesk",
    "securelife_insurance_faq.docx": "SecureLife Insurance",
    "shipit_faq.docx": "ShipIt",
    "shipit_deployment_user_guide.pdf": "ShipIt",
    "skyline_airlines_faq.docx": "Skyline Airlines",
    "swiftcart_returns_faq.docx": "SwiftCart",
    "urbanbank_cards_faq.docx": "UrbanBank",
}


def get_product_for_file(filename: str) -> str:
    """Return the canonical product name for a source filename."""
    name = Path(filename).name
    if name not in FILENAME_TO_PRODUCT:
        raise ValueError(f"Unknown source file: {name!r}")
    return FILENAME_TO_PRODUCT[name]
