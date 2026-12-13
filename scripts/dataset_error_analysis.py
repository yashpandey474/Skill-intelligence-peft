from collections import Counter

from datasets import load_dataset
from src.skill_extraction.data.models import Span
from src.skill_extraction.evaluation.models import PredictionError, PredictionErrorType
from src.skill_extraction.data.dataset_statistics import extract_spans
from src.skill_extraction.evaluation.span_metrics import calculate_precision, evaluate_strict_spans, calculate_f1, calculate_recall
from src.skill_extraction.baselines.dictionary_matcher import DictionaryMatcher, build_skill_lexicon
from src.skill_extraction.data.constants import dataset_name, dataset_revision
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)

def exact_match(
    span1: Span,
    span2: Span
):
    if span1.start_index == span2.start_index and span1.end_index == span2.end_index:
        return True

def overlap(span1: Span, span2: Span) -> bool:
    return (
        span1.start_index < span2.end_index
        and span2.start_index < span1.end_index
    )

dataset = load_dataset(
    dataset_name,
    revision=dataset_revision,
)

tags_feature_name = "tags_skill"
tokens_feature_name = "tokens"

lexicon = build_skill_lexicon(
    train_dataset=dataset["train"],
    feature=tags_feature_name
)
total_training_occurences = sum(lexicon.values())
logger.info(f"Constructed lexicon of size: {len(lexicon)} with total occurences: {total_training_occurences}")

dictionary_matcher = DictionaryMatcher(
    skill_lexicon=lexicon
)


# Prediction and evaluation on validation dataset
validation_dataset = dataset["validation"]
logger.info(f"Number of validation samples: {len(validation_dataset)}")
exact_matches, boundary_errors, spurious_spans, missing_spans = 0, 0, 0, 0
total_predictions = 0
total_gold_spans = 0

prediction_errors: list[PredictionError] = []

for sample_idx, sample in enumerate(validation_dataset):
    predicted_spans = dictionary_matcher.predict(
        tokens=sample[tokens_feature_name]
    )
    total_predictions+=len(predicted_spans)
    gold_spans = extract_spans(
        tokens=sample[tokens_feature_name],
        tags=sample[tags_feature_name]
    )
    total_gold_spans+=len(gold_spans)

    predicted_spans = sorted(
        predicted_spans,
        key = lambda span: span.start_index
    )

    gold_spans = sorted(
        gold_spans,
        key = lambda span: span.start_index
    )

    i = 0
    j = 0
    sentence = " ".join(sample["tokens"])

    while i < len(predicted_spans) and j < len(gold_spans):
        predicted = predicted_spans[i]
        gold = gold_spans[j]

        # exact match, handled by dataclass
        if exact_match(predicted, gold):
            i+=1
            j+=1
            exact_matches+=1
            continue

        elif overlap(predicted, gold):
            prediction_errors.append(
                PredictionError(
                    sentence=sentence,
                    gold_span=gold,
                    predicted_span=predicted,
                    error_type=PredictionErrorType.BOUNDARY_ERROR
                )
            )
            i+=1
            j+=1
            boundary_errors+=1
        elif predicted.end_index <= gold.start_index:
            # Spurious
            prediction_errors.append(
                PredictionError(
                    sentence=sentence,
                    predicted_span=predicted,
                    error_type=PredictionErrorType.SPURIOUS_SPAN
                )
            )
            i+=1
            spurious_spans+=1
        elif predicted.start_index >= gold.end_index:
            # Missed the gold span
            prediction_errors.append(
                PredictionError(
                    sentence=sentence,
                    gold_span=gold,
                    error_type=PredictionErrorType.MISSING_SPAN
                )
            )
            j+=1
            missing_spans+=1

    # remaining predictions are spurious
    while i < len(predicted_spans):
        prediction_errors.append(
            PredictionError(
                sentence=sentence,
                predicted_span=predicted_spans[i],
                error_type=PredictionErrorType.SPURIOUS_SPAN
            )
        )
        i+=1
        spurious_spans+=1

    while j < len(gold_spans):
        prediction_errors.append(
            PredictionError(
                sentence=sentence,
                gold_span=gold_spans[j],
                error_type=PredictionErrorType.MISSING_SPAN
            )
        )
        j+=1
        missing_spans+=1

for error in prediction_errors[:20]:
    logger.info(
        "Error type=%s | Gold Span=%s | Predicted Span=%s | Sentence=%s",
        error.error_type,
        error.gold_span,
        error.predicted_span,
        error.sentence
    )

logger.info(f"Total predictions: {total_predictions}")
logger.info(f"Total gold spans: {total_gold_spans}")

logger.info(f"Exact matches: {exact_matches}")
logger.info(f"Boundary errors: {boundary_errors}")
logger.info(f"Spurious: {spurious_spans}")
logger.info(f"Missing: {missing_spans}")

logger.info(
    f"Reconstructed FP {boundary_errors + spurious_spans}"
)

logger.info(
    f"Reconstructed FN: {boundary_errors + missing_spans}"
)

counts = Counter(
    error.error_type for error in prediction_errors
)

logger.info(f"Counts of prediction errors in validation dataset: {dict(counts)}")

    




