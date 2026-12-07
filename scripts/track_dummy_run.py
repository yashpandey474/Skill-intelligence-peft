import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment("skill-extraction-development")

with mlflow.start_run():
  mlflow.log_param("model_name", "roberta-base")
  mlflow.log_param("seed", 42)
  mlflow.log_param("learning_rate", 0.01)
  mlflow.log_metric("train_loss", 0.45)
  mlflow.log_metric("dev_span_f1", 0.78)
