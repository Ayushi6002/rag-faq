from rag_faqs.products import FILENAME_TO_PRODUCT, get_product_for_file


def test_guides_and_faqs_share_product_names() -> None:
    assert get_product_for_file("peopledesk_employee_handbook_guide.pdf") == "PeopleDesk"
    assert get_product_for_file("peopledesk_hr_faq.docx") == "PeopleDesk"
    assert get_product_for_file("cloudvault_user_guide_v3.pdf") == "CloudVault"
    assert get_product_for_file("cloudvault_faq.docx") == "CloudVault"
    assert len(FILENAME_TO_PRODUCT) == 15
