# clean_utils.py
def clean_text_with_mapping(text):
    """
    Normalize whitespace in a string while producing a mapping
    from original character positions → cleaned positions.
    """
    cleaned = []
    position_map = {}

    i = 0  # index in original text
    j = 0  # index in cleaned text
    in_whitespace = False

    while i < len(text):
        if text[i].isspace():
            if not in_whitespace:
                # First whitespace becomes " "
                cleaned.append(' ')
                position_map[i] = j
                j += 1
                in_whitespace = True
            else:
                # Collapsed whitespace — removed
                position_map[i] = None
            i += 1
        else:
            # Normal character
            cleaned.append(text[i])
            position_map[i] = j
            j += 1
            in_whitespace = False
            i += 1

    return ''.join(cleaned), position_map


def map_position(original_pos, position_map):
    """
    Map an original character index to the cleaned-text index.

    If original_pos was removed (due to whitespace collapsing), look ahead
    for the nearest retained index.
    """
    mapped = position_map.get(original_pos)
    if mapped is not None:
        return mapped

    for offset in range(1, 20):  
        check_pos = original_pos + offset
        if check_pos in position_map and position_map[check_pos] is not None:
            return position_map[check_pos]

    return None


def process_answers(raw_answers, position_map):
    """
    Clean answer text and remap its answer_start index.
    """
    cleaned_answers = []

    for ans in raw_answers:
        cleaned_text, _ = clean_text_with_mapping(ans["text"])

        start = map_position(ans["answer_start"], position_map)

        cleaned_answers.append({
            "text": cleaned_text,
            "answer_start": start if start is not None else -1
        })

    return cleaned_answers
