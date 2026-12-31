import hydra
import keras
import optuna
from matplotlib import pyplot as plt
from optuna import Trial
import copy

from src.flower_model import run_training

def objective(trial: Trial, config):
    """Train with the settings Optuna suggests and return the lowest validation loss."""
    learning_rate = trial.suggest_float("learning_rate", *config.tuning.learning_rate, log=True)
    dropout = trial.suggest_float("dropout", *config.tuning.dropout)
    hidden_units = trial.suggest_categorical("hidden_units", list(config.tuning.hidden_units))
    config_copy = copy.deepcopy(config)
    config_copy.model.optimizer.learning_rate = learning_rate
    config_copy.model.dropout = dropout
    config_copy.model.hidden_units = hidden_units
    keras.backend.clear_session()
    plt.close("all")
    return run_training(config_copy)

@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(config):
    """Search for the best hyperparameters and print the result."""
    study = optuna.create_study(direction="minimize", study_name="mobilenetv2-lr-dropout-units", storage="sqlite:///optuna.db", load_if_exists=True)
    study.optimize(lambda trial: objective(trial, config), n_trials=config.tuning.n_trials)
    print(study.best_params, study.best_value)

if __name__ == "__main__":
    main()