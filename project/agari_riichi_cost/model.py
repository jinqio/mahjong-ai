import json
import logging
import os

import numpy as np
from agari_riichi_cost.protocol import AgariRiichiCostProtocol
from base.model import Model
from hickle import hickle
from mahjong.constants import EAST, SOUTH
from mahjong.hand_calculating.hand_config import HandConfig
from mahjong.hand_calculating.scores import ScoresCalculator
from sklearn.metrics import accuracy_score, mean_squared_error, precision_recall_fscore_support

logger = logging.getLogger("logs")


class AgariRiichiCostModel(Model):
    model_attributes = {
        "optimizer": "adam",
        "loss": "sparse_categorical_crossentropy",
        "metrics": ["accuracy"],
    }

    output = "softmax"
    units = 1024
    batch_size = 512

    input_size = AgariRiichiCostProtocol.input_size
    output_size = AgariRiichiCostProtocol.output_size

    def print_best_result(self):
        best_result = sorted(self.after_epoch_attrs, key=lambda x: x["empirical"], reverse=True)[0]
        logger.info("Best result")
        logger.info(json.dumps(best_result, indent=2))

    def _get_test_files(self):
        """Get list of test file paths from data directory."""
        data_files = os.listdir(self.data_path)
        return [
            os.path.join(self.data_path, f)
            for f in data_files
            if f.startswith("test_")
        ]

    def _extract_han_fu_from_index(self, predicted_index):
        """Extract han and fu values from a predicted category index."""
        predicted_key = sorted(
            [
                category_key
                for category_key, index in AgariRiichiCostProtocol.HAND_COST_CATEGORIES.items()
                if index == predicted_index
            ]
        )[-1]

        if "-" in predicted_key:
            han, fu = predicted_key.split("-")
            return int(han), int(fu)
        else:
            return int(predicted_key), 0

    def _evaluate_single_prediction(self, original_cost, predicted_cost, is_dealer, counters):
        """Evaluate a single prediction and update counters."""
        if is_dealer:
            is_correct = self.is_dealer_hand_correctly_predicted(original_cost, predicted_cost)
        else:
            is_correct = self.is_regular_hand_correctly_predicted(original_cost, predicted_cost)

        if is_correct:
            counters["correct"] += 1

        for border in [30, 20, 10]:
            if self.error_border_predicted(original_cost, predicted_cost, border):
                counters[f"border_{border}"] += 1

    def _calculate_and_log_metrics(self, real_indices, predicted_indices, counters, epoch):
        """Calculate metrics from indices and counters, log results, and store if epoch is provided."""
        total_predictions = len(real_indices)

        accuracy = accuracy_score(real_indices, predicted_indices)
        precision, recall, fscore, _ = precision_recall_fscore_support(
            real_indices, predicted_indices, average="macro"
        )
        mean_squared_error_result = mean_squared_error(real_indices, predicted_indices)

        empirical_prediction = (counters["correct"] / total_predictions) * 100
        border_30_percent = (counters["border_30"] / total_predictions) * 100
        border_20_percent = (counters["border_20"] / total_predictions) * 100
        border_10_percent = (counters["border_10"] / total_predictions) * 100

        logger.info("accuracy: {}".format(accuracy))
        logger.info("precision: {}".format(precision))
        logger.info("recall: {}".format(recall))
        logger.info("fscore (more is better): {}".format(fscore))
        logger.info("mean squared error: {}".format(mean_squared_error_result))
        logger.info(f"30%: {border_30_percent}")
        logger.info(f"20%: {border_20_percent}")
        logger.info(f"10%: {border_10_percent}")
        logger.info(f"empirical: {empirical_prediction}")

        if epoch:
            self.after_epoch_attrs.append(
                {
                    "epoch": epoch,
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "fscore": fscore,
                    "mean_squared_error": mean_squared_error_result,
                    "empirical": empirical_prediction,
                    "30": border_30_percent,
                    "20": border_20_percent,
                    "10": border_10_percent,
                }
            )

    def calculate_predictions(self, model, epoch):
        """Calculate predictions and metrics for all test data."""
        real_indices = []
        predicted_indices = []
        counters = {"correct": 0, "border_30": 0, "border_20": 0, "border_10": 0}

        test_files = self._get_test_files()

        for test_file_path in test_files:
            test_data = hickle.load(test_file_path)
            test_input = np.asarray(test_data["input_data"]).astype("float32")
            test_verification = test_data["verification_data"]

            predictions = model.predict(test_input, verbose=1)
            logger.info("predictions shape = {}".format(predictions.shape))

            for i, prediction in enumerate(predictions):
                original_cost, original_han, original_fu, is_dealer = test_verification[i]

                # Get real index from original han/fu
                key = AgariRiichiCostProtocol.build_category_key(original_han, original_fu)
                real_index = AgariRiichiCostProtocol.HAND_COST_CATEGORIES[key]
                real_indices.append(real_index)

                # Get predicted index and extract han/fu
                predicted_index = np.argmax(prediction)
                predicted_indices.append(predicted_index)

                predicted_han, predicted_fu = self._extract_han_fu_from_index(predicted_index)

                # Calculate predicted cost
                hand = ScoresCalculator()
                player_wind = EAST if is_dealer else SOUTH
                config = HandConfig(player_wind=player_wind)
                predicted_cost = hand.calculate_scores(
                    han=predicted_han, fu=predicted_fu, config=config
                )["main"]

                # Evaluate prediction
                self._evaluate_single_prediction(original_cost, predicted_cost, is_dealer, counters)

        assert len(real_indices) == len(predicted_indices)
        self._calculate_and_log_metrics(real_indices, predicted_indices, counters, epoch)

    def error_border_predicted(self, original_cost, predicted_cost, border_percentage):
        first_border = predicted_cost - round((predicted_cost / 100) * border_percentage)
        second_border = predicted_cost + round((predicted_cost / 100) * border_percentage)

        if first_border < original_cost < second_border:
            return True

        return False

    def is_dealer_hand_correctly_predicted(self, original_cost, predicted_cost):
        assert original_cost >= 2000

        if original_cost <= 3900 and predicted_cost <= 5800:
            return True

        if 3900 < original_cost <= 5800 and predicted_cost <= 7700:
            return True

        if 5800 < original_cost <= 7700 and 3900 <= predicted_cost <= 12000:
            return True

        if 7700 < original_cost <= 12000 and 5800 <= predicted_cost <= 18000:
            return True

        if 12000 < original_cost <= 18000 and 7700 <= predicted_cost <= 24000:
            return True

        if original_cost > 18000 and predicted_cost > 12000:
            return True

        return False

    def is_regular_hand_correctly_predicted(self, original_cost, predicted_cost):
        assert original_cost >= 1300

        if original_cost <= 2600 and predicted_cost <= 3900:
            return True

        if 2600 < original_cost <= 3900 and predicted_cost <= 5200:
            return True

        if 3900 < original_cost <= 5200 and 2600 <= predicted_cost <= 8000:
            return True

        if 5200 < original_cost <= 8000 and 3900 <= predicted_cost <= 12000:
            return True

        if 8000 < original_cost <= 12000 and 5200 <= predicted_cost <= 16000:
            return True

        if original_cost > 12000 and predicted_cost > 8000:
            return True

        return False
