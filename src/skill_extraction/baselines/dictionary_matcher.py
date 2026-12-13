from collections import defaultdict

from src.skill_extraction.data.dataset_statistics import extract_spans, normalise_span
from src.skill_extraction.data.models import Span


def build_skill_lexicon(
    train_dataset,
    feature: str = "tags_skill"
) -> dict:
    # Dictionary of known entities used to identify entities from other text
    lexicon = {}
    for i, sample in enumerate(train_dataset):
        spans: list[Span] = extract_spans(
            sample["tokens"],
            sample[feature]
        )

        for span in spans:
            tokens = tuple(
                sample["tokens"][span.start_index:span.end_index]
            )
            tokens = tuple(
                token.casefold() for token in tokens
            )
            lexicon[tokens] = lexicon.get(tokens, 0) + 1
    return lexicon

class DictionaryMatcher:
    def __init__(self, skill_lexicon):
        lexicon = {}
        for k in skill_lexicon.keys():
            if not k:
                continue
            first_token = k[0]
            if first_token not in lexicon:
                lexicon[first_token] = []

            lexicon[first_token].append(k)
        for k, v in lexicon.items():
            lexicon[k] = sorted(v, key=len, reverse=True)

        self.lexicon = lexicon

    def predict(self, tokens) -> list[Span]:
        entity_spans = []
        normalised_tokens = [
            token.casefold() for token in tokens
        ]
        i = 0

        while i < len(tokens):
            # does this match the start of any entry in lexicon
            candidates = self.lexicon.get(
                normalised_tokens[i], []
            )
            matched_phrase = None
            for phrase in candidates:
                end_idx = i + len(phrase)
                candidate_tokens = tuple(
                    normalised_tokens[i:end_idx]
                )

                if candidate_tokens == phrase:
                    matched_phrase = phrase
                    break

            if matched_phrase is None:
                i += 1
                continue

            end_idx = i + len(matched_phrase)
            entity_spans.append(
                Span(
                    start_index=i,
                    end_index=end_idx,
                    entity_string=" ".join(tokens[i: end_idx])
                )
            )

            # Move past the matched phrase
            i = end_idx

        return entity_spans


        