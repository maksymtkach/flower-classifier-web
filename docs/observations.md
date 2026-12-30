# Data

# Experiments

## EXP-001 (Initial run)

1. **What did I want to find out:** this was an initial run to see how everything (Mlflow, Hydra and dvc) works together
2. **What surprised me, or what did I see:** training took 35 mins
3. **What did I decide because of it:** move training to the Apple GPU via `tensorflow-metal` to shorten the experiment cycle

## EXP-002 (Run (tensorflow-metal))

1. **What did I want to find out:** whether moving to the Apple GPU can shorten the experiment cycle
2. **What did I change:** added `tensorflow-metal` dep

## EXP-003 (MLflow logging fix)

1. **What did I change:** 
```python
@hydra.main(version_base="1.3", config_path=str(PROJECT_ROOT), config_name="config")
def main(config):
    # where the mlflow logbook is
    mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
    # opens the right chapter
    mlflow.set_experiment("flower-classifier-exp")

    train_set, validation_set, image_cat = load_datasets(AUGMENTED_DIR)
    # records loss and accuracy per epoch, optimizer settings and the trained model
    mlflow.keras.autolog()

    # starts a new page so everything logged inside the block belongs to this run
    with mlflow.start_run():
        # turns the nested Hydra config into flat entries like model.dropout
        params = OmegaConf.to_container(config, resolve=True)
        mlflow.log_params(flatten_dict(params))
        # attaches the full config as a file
        mlflow.log_text(OmegaConf.to_yaml(config, resolve=True), "config.yaml")
```

## EXP-004 (Basic Dropout [0, 0.3, 0.5])

1. **What did I want to find out:** I wanted to see how sweep works, so I selected 3 values for dropout hyperparam
2. **What did I change:** I added `Dropout` between `Dense` layers and `dropout_sweep.yaml` with values I want to experiment with
3. **What surprised me, or what did I see:** I was surprised by how this was represented as 3 separate runs
4. **What did I decide because of it:** I saw that `dropout=0.5` works best because it has highest val accuracy among other dropouts. On the other hand it was suspicious as val acc was 0.944 and train acc was 0.941, so I decided to run another experiment with `dropout=0.5` and introduced seed so runs become reproducible and explainable 

### Points to clarify:
1. I forgot how sweeping works. Do I need to specify something in command to run training so hydra uses sweep or it is automatically used on fly (cz I remember config.yaml is a base so it is used even with common run
    > `... --multirun +experiment=dropout_sweep`
3. Dropout makes specified part of the layer keep results (do not give them to the next layer), right?
    > At 0.5, a random half of that layer's outputs is set to zero at each training step, so the model can't rely on a few of them. It's switched off during validation.

## EXP-005 (Leak-free split on `6dc744a`)

### Data Leakage Problem

On `85576d7d` (Add train/val/test split stage to DVC pipeline).
I noticed that `augment_and_save_dataset` (which is used in `prepare_data.py (28 line)`) from `augmentation.py` 
was basically writing 6 copies of the photo into `flower_photos_augmented/{class}/` (original and augmented copies).
I was wondering because there was no split at all so all photos were at the same place and this folder was used in essential parts of data loading
For instance, `flower_model.py` loads images from this exact folder (`load_datasets(AUGMENTED_DIR)`)
Than in `tf.keras.preprocessing.image_dataset_from_directory` (from `prepare_data.py`) shuffles and splits subsets.
This is where data leak happens

1. **What did I change (in `9ea97c09` and `6dc744a9`):**
    - I implemented split_data.py so it can split source data into train/val/test subsets (each original photo goes exactly to one subset); 
    - added to config.yaml values that were hardcoded previously and moved config files to /config; 
    - implemented complex reproducible augmentation pipeline; 
    - make augmentation:main use train as input
2. **What surprised me, or what did I see:** this run failed (duration is 4.8 mins) but it seems to me that the run failed after training.
3. **What was the problem:** `list((AUGMENTED_DIR / 'sunflowers').glob('*'))[1]` but this was looking in the old `flower_photos_augmented` which was gone
4. **Observations (old pipeline -> new pipeline):**
   - train acc climbed from 0.788 to 0.927
   - val acc stayed around 0.894
   **Note:** the new pipeline used 5 epochs, made 2 augmented copies per image, while the old one used 10 epochs, made 5 augmented copies per image
   **Conclusion:** data leak was solved; diff in train and val acc points to overfitting; other diff could impact the results

## EXP-006 (Baseline (model not saved) on `5678e5c2`)

1. **What did I want to find out:** wanted to test whether the baseline model can be trained successfully after all fixes
2. **What did I change:** I moved all hardcoded values to config file
3. **What surprised me, or what did I see:** I noticed that models for `Smoke test: leak-free split` and for this run were labeled as `Failed` while runs were `Finished`
4. **What was the problem:** `Finished` means the script ran to the end. `Failed` means MLflow couldn't save the trained model. 
Probably moving to uv upgraded Keras to newer version that caused the problem with incompatible input values between MLflow and Keras.
5. **What did I decide because of it:** I changed Sequential to Input with shape

### Points to clarify:
- include_top, pooling, weights(?? so imagenet is not just dataset, but more dataset + weights)
- Sequential - the box to put layers in
- Input vs input_shape
- Dense
- Rescaling
- activations
- optimizer and loss

## EXP-007 (Smoke test: log figures on `38a59c74`)

1. **What did I change:** I implemented Confusion Matrix / Training curves plotting, fixed the problem with incompatibility so model can be saved afterward
2. **What surprised me, or what did I see:** Training curve seems to be invalid but actually it is because run had only one epoch
3. **What succeed:** first epoch of the smoke test also matches the old baseline exactly (Input didn't change anything);
matrix is correct too ()
4. **What did I decide because of it:** to run the full baseline (expected: same numbers as in EXP-006 / Baseline (model not saved))

## EXP-008 (Baseline: leak-free split on `38a59c74` with `epochs=10`)

1. **What surprised me, or what did I see:** validation loss is growing after 3rd epoch which indicates overfitting
2. **What did I decide because of it:** create a callback for early stopping (put values for patience and monitor in config) to stop training and save best model

# Web Development

## Async def vs def
1. `async` is a good fit when your code mostly waits, for a database or another website for example (at every `await` our app can do something else)
2. `model.predict` doesn't wait, it calculates (Keras's predict is a normal function: it starts calculating immediately and returns the finished answer)
3. Difference between JS and Python:
   - `await` is allowed on a normal func but useless because the func still blocks while it runs
   - `await` gives an error when run on a normal func
4. `await file.read()` is the async version (inside `async def`)
5. `file.file.read()` is the normal version

# Ruff

1. `uv run ruff check src` - lists each problem with its file, line and a code, such as F401 for an unused import
2. `uv run ruff check src --fix` - to fix
3. `uv run ruff format src` - to format
4. `uv run ruff check src --select D103` - lists every func without docstring

## First `ruff check src` on `dd8c6c7d` - 11 errors

1. `src/augmentation.py:1:1`: Import block is un-sorted or un-formatted -> Organize imports (order)
2. `src/evaluation.py:1:1`: Import block is un-sorted or un-formatted -> Organize imports (order)
3. `src/flower_model.py:1:1`: Import block is un-sorted or un-formatted -> Organize imports (order)
4. `src/flower_web.py:1:1`: Import block is un-sorted or un-formatted -> Organize imports (order)
5. `src/flower_web.py:39:38`: Local variable `e` is assigned to but never used -> Remove assignment to unused variable `e`
6. `src/flower_web.py:40:53`: f-string without any placeholders -> Remove extraneous `f` prefix
7. `src/prepare_data.py:1:1`: Import block is un-sorted or un-formatted -> Organize imports (order)
8. `src/utils/download.py:1:1`: Import block is un-sorted or un-formatted -> Organize imports (order)
9. `src/utils/files.py:1:1`: Import block is un-sorted or un-formatted -> Organize imports (order)
10. `src/utils/files.py:7:5`(note): Return the condition `len(os.listdir(path)) != 0` directly -> Replace with `return len(os.listdir(path)) != 0`
11. `src/utils/files.py:12:16`(note): Unpacked variable `file_ext` is never used -> Prefix it with an underscore or any other dummy variable pattern

Note: `uv run ruff check src --fix --unsafe-fixes` was safe

# Pytest

- `@pytest.fixture` - test functions request fixtures they require by declaring them as arguments
- `@pytest.fixture(autouse=True)` - fixture happens automatically, both tests are affected by it, even though neither test requested it
- `@pytest.mark.parametrize` - enables parametrization of arguments for a test function (num of combinations = num of test runs)

# GitHub Actions

Gives an empty Linux container for a few minutes after every push, and follows the list of steps on it

