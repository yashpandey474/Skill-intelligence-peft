non_entity_tag = "O"

def validate_bio(tags):
    if not tags:
        return {"result": True}  # Empty list is considered valid

    current_entity_tag = None
    for i, tag in enumerate(tags):
        if tag == non_entity_tag:
            current_entity_tag = tag
            continue

        if not tag.startswith("B") and not tag.startswith("I"):
            error_reason = f"Invalid tag format at index {i}: {tag}"
            return {
                "result": False, 
                "error_reason": error_reason,
                "error_tag_index": i
            }  # Invalid tag format

        if tag.startswith("I"):
            if not current_entity_tag or not current_entity_tag.startswith("B"):
                error_reason = f"Invalid sequence at index {i}: 'I' tag without preceding 'B' tag"
                print(f"for tags: ", tags, " error: ", error_reason)
                return {
                    "result": False,
                    "error_reason": error_reason,
                    "error_tag_index": i
                }  # 'I-' tag without preceding 'B-' tag
            
        elif tag.startswith("B"):
            current_entity_tag = "B"
        else:
            current_entity_tag = tag

    return {"result": True}
