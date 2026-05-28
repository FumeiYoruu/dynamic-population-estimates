# Dynamic Population Estimates from Ground Features

Code for the paper:

> **Dynamic Population Estimates from Ground Features**

This repository contains the full pipeline for estimating dynamic (hourly) population in geographic hexagons from static ground features: Points of Interest (POI) and road network data from open map sources.

---

## Overview

The pipeline has four stages:

```
1. Population Counting  →  2. Feature Extraction  →  3. Data Preparation  →  4. Model Training
   (GPS traces)              (POI + roads)              (merge, pivot)           (NN models)
```


---

## Setup

```bash

pip install -r requirements.txt

# For PyTorch (CPU)
pip install torch torchvision torchaudio

# For PyTorch (GPU - CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## Population Counting from GPS Traces

The GPS data is a parquet file with columns: `caid`, `latitude`, `longitude`, `utc_timestamp`.

Configure the region in [src/config.py](src/config.py) (default: LA metro, k=60 rings at resolution 8).

The counting pipeline  uses internal scripts not included in this release. The output is `weekly_hourly_hexagon_averages.parquet` — a parquet file with columns `h3_cell`, `day_of_week`, `hour_of_day`, `avg_weighted_people_count`, and optionally `avg_population_ratio`.

---

## Feature Extraction

### POI Data

Download POI data from Overture Maps (open data):

```bash
python -m src.feature_extraction.download_overture_pois --region la_metro --output la.geojson
```

Count POI categories per hexagon:

```bash
# Set ACTIVE_REGION in src/config.py first, then:
python -m src.feature_extraction.count_poi_types_by_hexagon_generic --input la.geojson
# Outputs: {prefix}_hexagon_poi_counts.csv
```

### Road Network Data

Extract road features from Overture Maps:

```bash
python -m src.feature_extraction.extract_osm_road_data --output la_hexagon_road_features.csv
```

### Road Feature Preprocessing (optional)

`preprocess_road_features.py` applies road-specific transformations before merging: sparse column removal, log1p on length/density columns, and derived features (major/minor road ratios, intersection density, hierarchy-weighted accessibility score, type entropy). Output is a drop-in replacement for the raw road CSV.

```bash
python -m src.preprocessing.preprocess_road_features \
  --input la_hexagon_road_features.csv \
  --output la_hexagon_road_features_processed.csv
```

### Merge POI and Road Features

```bash
python -m src.preprocessing.merge_poi_and_road_features \
  --poi la_hexagon_poi_counts.csv \
  --roads la_hexagon_road_features.csv \
  --output la_hexagon_combined_features.csv
```

---

## Data Preparation

### Unified preprocessing

Creates both multi-output and sequential datasets from the same filtered base data, ensuring the same hexagons appear in train/val/test across both model types. This is used for all experiments in the paper.

```bash
python -m src.preprocessing.preprocess_unified \
  --weekly weekly_hourly_hexagon_averages.parquet \
  --poi la_hexagon_combined_features.csv \
  --output_base unified_data_la

```

---

## Model Training


### Multi-output model

Predicts all 168 hours of a typical week simultaneously from static POI + road features:

```bash
python -m src.training.train_multioutput_multicity \
  --data_dirs unified_data_la_multioutput unified_data_sf_multioutput unified_data_lv_multioutput \
  --city_names la sf lv \
  --target_type total \
  --experiment_name multicity_multioutput \
  --epochs 100 \
  --batch_size 32
```

### Sequential model

Predicts current-hour population from POI + road features + cyclic temporal encodings + previous-hour population:

```bash
python -m src.training.train_sequential_multicity \
  --data_dirs unified_data_la_sequential unified_data_sf_sequential unified_data_lv_sequential \
  --city_names la sf lv \
  --experiment_name multicity_sequential \
  --epochs 100 \
  --batch_size 512
```

Trained models are saved to `models/<experiment_name>/`.

---

## Geographic Configuration

Edit [src/config.py](src/config.py) to select or define a region. The three cities used in the paper are pre-configured:

| Region | Center | Resolution | K-rings |
|--------|--------|-----------|---------|
| `la_metro` | 34.05, -118.24 | 8 | 60 |
| `san_francisco` | 37.77, -122.42 | 8 | 60 |
| `las_vegas` | 36.17, -115.14 | 8 | 60 |

Change `ACTIVE_REGION` at the top of `src/config.py` to switch which city scripts operate on.

---

## Project Structure

```
src/
  config.py                          # Geographic region configuration
  utils/
    h3_utils.py                      # H3 hexagon helpers
    geometry_utils.py                # Line-hexagon boundary intersection
  preprocessing/
    preprocess_unified.py            # unified multi-output + sequential prep 
    preprocess_multioutput_data.py   # Multi-output data prep
    preprocess_sequential_data.py    # Sequential data prep
    preprocess_road_features.py      # Road feature preprocessing
    merge_poi_and_road_features.py   # Merge POI + road feature tables
  feature_extraction/
    download_overture_pois.py              # Download POI data from Overture Maps
    count_poi_types_by_hexagon_generic.py  # POI counts per hexagon
    extract_osm_road_data.py               # Road features from OSM
  training/
    multioutput_model.py             # Multi-output NN architecture
    train_sequential.py              # Sequential model architecture + training utilities
    train_multioutput.py             # Single-city multi-output training
    train_multioutput_multicity.py   # Multi-city multi-output training
    train_sequential_multicity.py    # Multi-city sequential training
    adaptive_architecture.py         # Auto-scaling hidden layer dimensions (on by default)
```

