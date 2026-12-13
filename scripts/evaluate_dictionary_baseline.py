from datasets import load_dataset
from src.skill_extraction.data.dataset_statistics import extract_spans
from src.skill_extraction.evaluation.span_metrics import calculate_precision, evaluate_strict_spans, calculate_f1, calculate_recall
from src.skill_extraction.baselines.dictionary_matcher import DictionaryMatcher, build_skill_lexicon
from src.skill_extraction.data.constants import dataset_name, dataset_revision
# pinned so that newer versions dont change the results we get
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)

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


logger.info(f"Constructed lexicon of size: {len(lexicon)}")

dictionary_matcher = DictionaryMatcher(
    skill_lexicon=lexicon
)

logger.info(F"Built dictionary matcher")

# Prediction and evaluation on validation dataset
validation_dataset = dataset["validation"]
logger.info(f"Number of validation samples: {len(validation_dataset)}")
tp, fp, fn = 0, 0, 0
for i, sample in enumerate(validation_dataset):
    predicted_spans = dictionary_matcher.predict(
        tokens=sample[tokens_feature_name]
    )
    gold_spans = extract_spans(
        tokens=sample[tokens_feature_name],
        tags=sample[tags_feature_name]
    )
    eval_result = evaluate_str ct_spans(
        gold_spans=gold_spans,
        predicted_spans=predicted_spans
    )

    tp+=eval_result.tp
    fp+=eval_result.fp
    fn+=eval_result.fn



precision = calculate_precision(
    tp=tp,
    fp=fp
)

recall = calculate_recall(
    tp=tp,
    fn=fn
)

f1 = calculate_f1(
    precision=precision,
    recall=recall
)

logger.info(f"Metrics on validation dataset: precision={precision} recall={recall} f1={f1}")



