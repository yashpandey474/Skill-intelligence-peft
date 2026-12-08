non_entity_tag = "O"

def validate_bio(tags):
    if not tags:
        return True  # Empty list is considered valid

    current_entity_tag = None
    for i, tag in enumerate(tags):
        if tag == "O":
            continue

        if not tag.startswith("B") and not tag.startswith("I"):
            fail_reason = "Invalid tag format at index {i}: {tag}"
            return {
                "result": False, 
                "reason": fail_reason,
                "tag_index": i
            }  # Invalid tag format

        if tag.startswith("I"):
            if current_entity_tag == non_entity_tag:
                print(f"Invalid sequence at index {i}: 'I' tag without preceding 'B' tag")
                return False  # 'I-' tag without preceding 'B-' tag

            current_entity_tag = "I"

        elif tag.startswith("B"):
            current_entity_tag = "B"

    return True
