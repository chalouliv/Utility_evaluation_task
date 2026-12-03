from pathlib import Path
import pandas as pd

NAME = "load_real"

def load(cfg) -> dict:
    ## Load real data. Returns the dataframes and feature order.
    train = pd.read_csv(cfg["paths"]["real_train"])
    test = pd.read_csv(cfg["paths"]["real_test"])
    return {
        "train": train,
        "test": test    
    }

def task_of(target: str, spec: dict) -> str:
    ## "regression", "classification" (binary, spec has positive_class) or "multiclass" (spec has classes)
    if spec["type"] == "regression":
        return "regression"
    if spec["type"] != "classification":
        raise ValueError(f"Unknown type {spec['type']} for target {target}")
    if ("positive_class" in spec) == ("classes" in spec):
        raise ValueError(f"Classification target {target} needs exactly one of positive_class (binary) or classes (multiclass)")
    if "positive_class" in spec:
        return "classification"
    if len(spec["classes"]) < 3:
        raise ValueError(f"Target {target} lists {len(spec['classes'])} classes; use positive_class for a binary target")
    return "multiclass"

def get_xy(data: dict, split:str, target:str, data_cfg:dict) -> dict:
    ## todo: make sure features are all in the same order
    ## Split data into x and y, as in custom_TVAE's utility.get_xy. data_cfg is cfg["data"].
    ## Features: every column except the targets and data_cfg["exclude_columns"].
    ## Binary classification: y is 1 for the target's positive_class and 0 otherwise.
    ## Multiclass: y is the label's position in the target's classes list (classes[i] -> i).
    df = data[split]
    targets = data_cfg["target"]
    excluded = set(targets) | set(data_cfg.get("exclude_columns", []))
    features = [c for c in df.columns if c not in excluded]
    y = df[target]
    task = task_of(target, targets[target])
    if task == "classification":
       y = (y == targets[target]["positive_class"]).astype(int).rename(target)
    elif task == "multiclass":
        classes = targets[target]["classes"]
        ## Compare as strings so labels read from the CSV as numbers still match the config
        codes = y.astype(str).map({str(label): i for i, label in enumerate(classes)})
        unknown = sorted(y[codes.isna()].astype(str).unique())
        if unknown:
            raise ValueError(f"Target {target} in the {split} data has labels {unknown} that are not in its classes {classes}")
        y = codes.astype(int).rename(target)
    return {
        "X" : df[features], 
        "y" : y,
        "features" : features, 
        "target" : target
    }

def run(cfg, dpath): 
    real = load(cfg)
    print(f"Loaded real data trainset of size {real["train"].info()} and testset of size {real["test"].info()})")
    return print(f"Done {NAME}.")