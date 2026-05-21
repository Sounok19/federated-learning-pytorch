from flwr.serverapp.strategy import FedAdagrad


class CustomFedAdagrad(FedAdagrad):
    """
    Custom FedAdagrad strategy that:
    1. Keeps default training aggregation
    2. Aggregates client evaluation accuracy
    3. Combines client accuracy with global accuracy using alpha
    """

    def __init__(self, alpha: float = 0.7, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.latest_global_accuracy = None  # set from server_app.py

    # ---------------------------------------------------
    # TRAINING AGGREGATION (UNCHANGED)
    # ---------------------------------------------------
    def aggregate_train(self, server_round: int, replies):
        print(f"\n[CustomFedAdagrad] Aggregating TRAIN round {server_round}")
        print(f"Number of client replies: {len(replies)}")

        # Use FedAdagrad's default behavior
        return super().aggregate_train(server_round, replies)

    # ---------------------------------------------------
    # EVALUATION AGGREGATION (CUSTOM)
    # ---------------------------------------------------
    def aggregate_evaluate(self, server_round: int, replies):
        print(f"\n[CustomFedAdagrad] Aggregating EVALUATION round {server_round}")

        if not replies:
            print("No evaluation replies received.")
            return None, {}

        total_examples = 0
        weighted_client_accuracy = 0.0

        # Each reply contains metrics sent by client_app.py
        for reply in replies:
            metrics = reply.content["metrics"]

            client_acc = metrics["client_accuracy"]
            num_examples = metrics["num-examples"]

            weighted_client_accuracy += client_acc * num_examples
            total_examples += num_examples

        # Final weighted client accuracy
        weighted_client_accuracy /= total_examples

        # Global accuracy (computed in server_app.py)
        global_accuracy = self.latest_global_accuracy

        # Alpha-weighted accuracy
        if global_accuracy is None:
            alpha_accuracy = weighted_client_accuracy
        else:
            alpha_accuracy = (
            self.alpha * weighted_client_accuracy
            + (1 - self.alpha) * global_accuracy
        )

        # Logging (VERY useful for debugging & viva)
        print(f"Weighted client accuracy : {weighted_client_accuracy:.4f}")
        print(f"Global accuracy          : {global_accuracy}")
        print(f"Alpha ({self.alpha}) accuracy : {alpha_accuracy:.4f}")

        # Return aggregated metrics to Flower
        return  {
            "client_accuracy": weighted_client_accuracy,
            "global_accuracy": global_accuracy,
            "alpha_accuracy": alpha_accuracy,
        }
