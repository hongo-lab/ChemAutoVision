<p align="center">
  <img src="assets/logo.png" width="350">
</p>


# Requirements
- [Docker](https://docs.docker.com/engine/install/)
- [Docker Compose](https://docs.docker.com/compose/install/)
- NVIDIA Container Toolkit

## Packages

This project uses [Poetry](https://python-poetry.org/) as the package manager. 
All dependencies and their versions are defined in `pyproject.toml`.

# Environment Setup
## When using Docker
### Create docker image
```
docker build -t [image_name] .
```

### Launch Container
```
docker run  -d --gpus all -v $(pwd):/chemAutoVision [image_name]
```

## When using Docker Compose
### Launch Container
```
docker compose up -d
```

You can confirm the launched container with the following command.
```
docker ps
```

## Library Install

You can access the container with the following command.

```
docker exec -it [container_id] bash
```

After accessing the container, run the following command in the directory containing `pyproject.toml`. 

```
poetry install
```

# Dataset
All datasets used in the manuscript are generated with the following command. Dataset splitting is also performed.

[task_name] accepts one of the following: FreeSolv, ESOL, Lipo, BBBP, hERG,
P-gp, CYP3A4, QM9_homo, QM9_lumo, QM9_mu

```
docker exec -w /chemAutoVision/src [container_id] python3 generate_data.py --task_name [task name]
```

The generated dataset is saved to `/chemAutoVision/data`.
And the generated skeletal formula images are saved `/chemAutoVision/data/images/[task_name]`

## Data splitting strategy

By default the dataset is split randomly (train/val/test = 64/16/20), which is the splitting used in the manuscript.

A Chemprop-style balanced Bemis-Murcko scaffold split is also available via `--split_type balanced_scaffold`. It retains the manuscript's train/val/test ratio of 64/16/20 and assigns all molecules sharing the same scaffold to the same subset. `--split_seed` is required for a balanced scaffold split, and the split is reproducible for a given value.

```
docker exec -w /chemAutoVision/src [container_id] python3 generate_data.py --task_name [task name] --split_type balanced_scaffold --split_seed 1
```

The outputs include the scaffold method and seed so that they never overwrite random-split artifacts or another scaffold assignment:

| Artifact | `--split_type random` (default) | `--split_type balanced_scaffold` |
| --- | --- | --- |
| Dataset | `/chemAutoVision/data/[task_name]_img.pkl` | `/chemAutoVision/data/balanced_scaffold_seed1_[task_name]_img.pkl` |
| Split CSVs | `/chemAutoVision/data/{train,val,test}_[task_name]_img.csv` | `/chemAutoVision/data/{train,val,test}_balanced_scaffold_seed1_[task_name]_img.csv` |
| Images | `/chemAutoVision/data/images/[task_name]` | `/chemAutoVision/data/images/balanced_scaffold_seed1_[task_name]` |

## Derived quantile classification

FreeSolv, ESOL, and Lipo can also be generated as binary classification tasks.
The molecules are split first, thresholds are fitted from the training targets
only, and those fixed thresholds are then applied to the validation and test
folds. The middle band is labeled `-1` and excluded by the training loaders.

```bash
# Lower/upper thirds
python3 generate_data.py --task_name FreeSolv --label_scheme tertile_extremes

# Lower/upper quarters
python3 generate_data.py --task_name FreeSolv --label_scheme quartile_extremes
```

Tertile artifacts use `cls_t_` and quartile artifacts use `cls_q_`, for example
`cls_t_FreeSolv_img.pkl` and `train_cls_t_FreeSolv_img.csv`. Each pickle has a
matching `.metadata.json` file containing the fitted thresholds and fold class
counts. Pass the same `--label_scheme` to classification training:

```bash
python3 experiment_image_classifier.py [other options] \
    --task_name FreeSolv --label_scheme tertile_extremes

python3 experiment_graph.py [other options] \
    --task_name FreeSolv --dataset_type classification \
    --label_scheme tertile_extremes
```

The images are written to a separate directory because the legacy dataset image
file names are derived from the post-split row index, which differs between the
two strategies. QM9 uses a canonical-SMILES hash as the image file name so
images can be reused safely within the same split strategy.

When training a model on a balanced-scaffold dataset, pass the same `--split_type balanced_scaffold --split_seed 1` to the training scripts so that they load the corresponding dataset. Some scaffold distributions can make a requested fold empty; data generation fails early in that case instead of creating an unusable dataset. Seed `1` has been validated for FreeSolv.

`experiment_graph.py` accepts the same options. Its hyperparameter search,
training, prediction, and evaluation all use the selected train/val/test CSVs:

```
python3 experiment_graph.py [other options] --split_type balanced_scaffold --split_seed 1
```

When `--atom_descriptors_path` is used, every train/val/test descriptor pkl must
have a corresponding `*.meta.json` provenance sidecar. Feature-generation code
must call `utils.atom_descriptor_metadata.write_atom_descriptor_metadata()`
immediately after writing each final pkl. The graph experiment verifies the
split method and seed, subset, CSV name, molecule count, ordered-SMILES hash,
and descriptor-file hash before hyperparameter optimization starts. Missing or
legacy metadata is rejected rather than allowing an unverified experiment.

## CAM heatmaps and graph atom features

GradCAM, ScoreCAM, and LayerCAM heatmaps can be generated for an image model.
The source model run ID and explained class are part of the output path, so CAMs
from different models or targets cannot overwrite one another:

```text
results/cam/{dataset}/{split}/{source_run_id}/{cam_method}/{target_class}/{image_key}.npy
```

For example, a balanced scaffold split uses a directory such as
`results/cam/BBBP/balanced_scaffold_seed42/`. Generation manifests are stored
beside the heatmaps as `train_generation_manifest.csv`,
`val_generation_manifest.csv`, and `test_generation_manifest.csv`.

For example, from the `src` directory:

```bash
python generate_cam_heatmaps.py \
  --task_name BBBP \
  --model_path ../models/example.h5 \
  --source_run_id SOURCE_MLFLOW_RUN_ID \
  --model_family autokeras \
  --task_type classification \
  --cam_method gradcam \
  --target_class positive
```

`--target_class` selects the score explained by CAM: `positive`, `negative`,
`predicted`, or `ground_truth`.  CAM-derived graph features intentionally reject
`ground_truth`, because selecting an explanation target from the true label
would leak the target into the graph-model input.

For classification tasks, faithfulness evaluation can compare CAM-ordered
deletion and insertion curves with repeated random-order baselines:

```bash
python evaluate_cam.py \
  --eval_type faithfulness \
  --task_name BBBP \
  --model_path ../models/example.h5 \
  --source_run_id SOURCE_MLFLOW_RUN_ID \
  --model_family autokeras \
  --task_type classification \
  --cam_method gradcam \
  --target_class positive \
  --random_baseline \
  --random_repeats 10 \
  --random_seed 10 \
  --no_mlflow
```

Deletion, insertion, and random ordering operate only on pixels whose RGB value
differs from white `(255, 255, 255)`. Thus the curve ratio is the fraction of
foreground pixels changed, and the 100% endpoints are exactly the white image
for deletion and the original image for insertion. The default ratio grid is
denser from 0--20%; pass `--steps` only when a legacy uniform grid is required.

Every molecule and repeat receives a deterministic seed derived from the base
seed, molecule key, repeat index, dataset, and split. The same random foreground
ordering is used for that repeat's deletion and insertion curves. Random curves
are cached outside the CAM-method directory and reused by GradCAM, ScoreCAM,
and LayerCAM. Per-step prediction scores are stored in compressed NPZ files,
per-repeat seeds and AUCs in `*.csv.gz`, and paired CAM-versus-random gains in
the method's `*_results.csv`. The random baseline is intentionally restricted
to classification tasks. Cache metadata hashes the model and source image
contents, so replacing either invalidates the cache. Cache files are published
atomically with metadata written last; incomplete or stale caches are discarded
and recomputed automatically.

For `--target_class positive`, faithfulness curves are evaluated only for
molecules the model predicts as positive (`P(y=1) >= 0.5`). Predicted-negative
rows remain in `*_results.csv` with status `excluded_predicted_negative`.
Evaluated rows carry `prediction_outcome=TP` or `FP`, and separate
`*_faithfulness_summary_tp.csv` and `*_faithfulness_summary_fp.csv` files are
written alongside the combined predicted-positive summary.

Plot the saved test-set curves as one three-panel figure per dataset. Curves
recorded as no-signal remain excluded:

```bash
python src/plot_cam_faithfulness_curves.py \
  --target-class positive
```

New results and plots are separated from the legacy all-pixel outputs under
`results/cam/faithfulness_foreground/` and
`results/cam/faithfulness_plots_foreground/`, respectively.

The panels are ordered GradCAM, LayerCAM, and ScoreCAM. Use
`--target-class predicted` for predicted-class explanations, or `--datasets`
followed by dataset names to generate only selected figures. Solid lines show
CAM-ordered deletion/insertion curves, and dashed lines show the corresponding
repeated random-order baselines for the same evaluated molecules.

The default command creates both output views under the output directory:

- `by_model/{dataset}/`: one figure for every split and training seed. Bands
  show molecule-level SD within that model.
- `by_split/{dataset}/`: one figure for every split. Each model is summarized
  first, then seeds 10, 42, and 99 are averaged with equal model weight. Faint
  lines show individual seed means and bands show between-seed SD.

For the positive target, each view contains the combined predicted-positive
figure plus `_tp` and `_fp` figures. Use `--outcome-groups all`,
`--outcome-groups tp fp`, or a single group to select the desired outputs.

Use `--view by_model` or `--view by_split` to generate only one view.

Generate strict Chemprop per-atom features after all requested heatmaps exist:

```bash
python generate_cam_graph_features.py \
  --task_name BBBP \
  --source_run_id SOURCE_MLFLOW_RUN_ID \
  --task_type classification \
  --cam_methods gradcam scorecam layercam \
  --target_class positive
```

Missing, non-finite, or incorrectly shaped heatmaps are errors. Constant CAMs
are recorded as `*.no_signal.json` rather than zero-filled, and faithfulness
evaluation reports and skips those samples. CAM-derived graph descriptors stay
strict: descriptor files are written only after every requested heatmap in all
three subsets validates, and each output has the required `*.meta.json`
provenance sidecar.

The datasets for CYP3A4 inhibition, hERG inhibition, and P-gp substrate prediction were obtained from [Han et al.](https://doi.org/10.1021/acs.jcim.4c02122). In the original study, the files labeled `valid` were used as external validation datasets. Therefore, these external datasets were excluded from the data used for model training and evaluation in this study. For each task, the corresponding `train` and `test` files were concatenated and used as the source dataset.

# Model training
Model training and validation evaluation are performed with the following commands.
The trained models generated by running the scripts below are saved to `/chemAutoVision/models`.

The trained models generated in our study are available at the following URL:

https://jstorage.app.box.com/v/ChemAutoVision

For each classification and regression task, models were trained with multiple batch-size settings. Only the best-performing model for each task is provided. Model selection is based exclusively on validation metrics: validation ROC-AUC (`val_roc_auc`) for classification tasks and validation RMSE (`val_rmse`) for regression tasks. Test metrics are not used for model selection.


```
# Classification task
docker exec  -w /chemAutoVision/src [container_id] \
    python3 experiment_image_classifier.py \
        --gpu 0 \
        --task_name BBBP \
        --epochs 200 \
        --model_name autokeras \
        --batch_size 8 \
        --max_trials 100 \
        --execute_data_aug \
        --seed 99

docker exec  -w /chemAutoVision/src [container_id] \
    python3 experiment_image_classifier.py \
        --gpu 0 \
        --task_name BBBP \
        --epochs 200 \
        --hp_tuning keras_tuner \
        --model_name resnet18 \
        --batch_size 8 \
        --max_trials 100 \
        --seed 99 \
        --execute_data_aug 

# Regression task
docker exec  -w /chemAutoVision/src [container_id] \
    python3 experiment_image_regressor.py \
        --gpu 0 \
        --task_name FreeSolv \
        --epochs 200 \
        --model_name autokeras \
        --batch_size 8 \
        --max_trials 100 \
        --execute_data_aug \
        --seed 99

docker exec  -w /chemAutoVision/src [container_id] \
    python3 experiment_image_regressor.py \
        --gpu 0 \
        --task_name FreeSolv \
        --epochs 200 \
        --hp_tuning keras_tuner \
        --model_name resnet18 \
        --batch_size 8 \
        --max_trials 100  \
        --seed 99 \
        --execute_data_aug 
```

```
# QM9 image regression
python3 experiment_image_regressor.py \
    --gpu 0 --task_name QM9_homo \
    --epochs 200 --model_name autokeras --batch_size 8 --max_trials 100 --seed 99

# QM9 graph regression
python3 experiment_graph.py \
    --gpu 0 --task_name QM9_homo --dataset_type regression \
    --batch_size 8 --num_iter 20 --seed 99
```

# Validation Prediction
After training, each candidate model is evaluated on the validation data. The resulting predictions and corresponding ground-truth values are stored under `/chemAutoVision/results`, and the `val_*` metrics are recorded in MLflow.

The training scripts do not evaluate candidate models on the test data.

# Model selection and test evaluation

MLflow training runs are the source of truth for model discovery and metrics.
The evaluation workflow does not create evaluation-only MLflow runs.

Run the following commands from `/chemAutoVision/src`:

```
python3 evaluate.py dry-run
python3 evaluate.py validate --gpu 0
python3 evaluate.py select
python3 evaluate.py test --gpu 0
```

QM9 evaluation is selected explicitly by task name, for example:

```
python3 evaluate.py all --gpu 0 --task_name QM9_homo
```

`dry-run` checks that every expected training condition and saved model exists
in MLflow. `validate` recalculates `val_*` metrics in dedicated saved-model
validation runs. `select` chooses the best batch size using `val_roc_auc` for
classification or `val_rmse` for regression. Finally, `test` evaluates only
the selected models and adds `test_*` metrics to their canonical validation
runs.

### Canonical validation-run migration

For legacy ChemAutoVision classification results whose original training runs
were archived, promote the existing saved-model validation runs before running
`select` or `test`. The migration preserves the old training run as
`source_run_id`, uses the validation run as `run_id`, rebuilds the evaluation
CSVs, and writes a deterministic manifest for comparing machines.

Run a non-mutating check first:

```bash
python3 migrate_validation_runs.py \
  --tracking-uri ../mlruns \
  --validation-experiment-id 645489900222138469 \
  --results-dir ../results/evaluation \
  --manifest-path ../results/evaluation/validation_run_manifest.json
```

Apply only after the local and server `manifest_sha256` values match:

```bash
python3 migrate_validation_runs.py \
  --tracking-uri ../mlruns \
  --validation-experiment-id 645489900222138469 \
  --results-dir ../results/evaluation \
  --manifest-path ../results/evaluation/validation_run_manifest.json \
  --apply
```

Existing CSVs are backed up before replacement. The migration checks the full
BBBP/hERG validation matrix and exactly 12 selected ChemAutoVision models.

# Confirm metrics of trained model
## MLflow Tracking
Model training settings and evaluation metrics are recorded using MLflow. 
The recorded data, including parameters, metrics, and tags, is saved under `/chemAutoVision/mlruns/[experiment_id]`.

The recorded results can be viewed and compared using the [MLflow Tracking UI](https://mlflow.org/docs/latest/ml/tracking/).

You can start MLflow Tracking UI with following command.

```
docker exec -it [container_id] \
    mlflow ui \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri /chemAutoVision/mlruns \
    --gunicorn-opts "--timeout 300"
```

After starting MLflow Tracking UI, open `http://localhost:5000` in your browser.


