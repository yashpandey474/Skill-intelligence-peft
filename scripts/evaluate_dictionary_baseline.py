from datasets import load_dataset
from src.skill_extraction.data.dataset_statistics import extract_spans
from src.skill_extraction.evaluation.span_metrics import calculate_precision, evaluate_strict_spans, calculate_f1, calculate_recall
from src.skill_extraction.baselines.dictionary_matcher import DictionaryMatcher, build_skill_lexicon
from src.skill_extraction.data.constants import dataset_name, dataset_revision
import mlflow
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("skill-extraction-dictionary-baseline")

tags_feature_name = "tags_skill"
tokens_feature_name = "tokens"

with mlflow.start_run():
    mlflow.log_param("model_name", "dictionary-baseline")
    mlflow.log_param("dataset_name", dataset_name)
    mlflow.log_param("dataset_revision", dataset_revision)
    mlflow.log_param("evaluation_split", "validation")
    mlflow.log_param("matching_strategy", "leftmost_longest")
    mlflow.log_param("normalization", "casefold")


    dataset = load_dataset(
        dataset_name,
        revision=dataset_revision,
    )
    lexicon = build_skill_lexicon(
        train_dataset=dataset["train"],
        feature=tags_feature_name
    )
    total_training_occurences = sum(lexicon.values())
    mlflow.log_param("lexicon size", len(lexicon))
    mlflow.log_param(
        "total_training_occurrences",
        sum(lexicon.values())
    )

    logger.info(f"Constructed lexicon of size: {len(lexicon)} with total occurences: {total_training_occurences}")

    dictionary_matcher = DictionaryMatcher(
        skill_lexicon=lexicon
    )

    # Prediction and evaluation on validation dataset
    validation_dataset = dataset["validation"]
    logger.info(f"Number of validation samples: {len(validation_dataset)}")
    tp, fp, fn = 0, 0, 0
    total_prediction_time = 0
    for i, sample in enumerate(validation_dataset):
        start_time = time.perf_counter()
        predicted_spans = dictionary_matcher.predict(
            tokens=sample[tokens_feature_name]
        )
        end_time = time.perf_counter()
        prediction_time = end_time - start_time
        total_prediction_time += prediction_time

        gold_spans = extract_spans(
            tokens=sample[tokens_feature_name],
            tags=sample[tags_feature_name]
        )
        eval_result = evaluate_strict_spans(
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

    mlflow.log_metric("tp", tp)
    mlflow.log_metric("fp", fp)
    mlflow.log_metric("fn", fn)
    mlflow.log_metric("total_prediction_time", total_prediction_time)
    mlflow.log_metric("average_prediction_time", total_prediction_time/len(validation_dataset))

    mlflow.log_metric("strict_precision", precision)
    mlflow.log_metric("strict_recall", recall)
    mlflow.log_metric("strict_span_f1", f1)

    logger.info(
        f"""
        Metrics on validation dataset: 
        precision={precision} recall={recall} f1={f1}
        TP={tp} FP={fp} FN={fn}
        """
    )






