
from pipeline_prefect import all_flow, DATA_PATH, MODEL_PATH


if __name__ == "__main__":

    all_flow.serve(
        name="ml-pipeline-all",
        cron="0 2 * * *",
        parameters={
            "data_path": str(DATA_PATH),
            "model_path": str(MODEL_PATH)
        },
        tags=["mlops", "customer-churn"]
    )
