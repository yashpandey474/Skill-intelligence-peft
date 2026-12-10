from src.skill_extraction.data.bio_validator import validate_bio
sequences_to_test = {
    ("O", "O", "O"): True,
    ("B", "I", "I", "O"): True,
    ("B", "B", "I"): True,
    ("O", "I"): False,
    ("B", "O", "I"): False,
    ("B", "I", "O", "B", "I"): True,
    (): True,
    ("X", "O"): False,
}

for sequence, result in sequences_to_test.items():
    test_result = validate_bio(
        sequence
    )

    assert test_result["result"] == result, f"For sequence: {sequence}, test result: {test_result["result"]} does not match configured result: {result}"