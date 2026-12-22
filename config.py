def get_config():
    return {
        # Training
        "batch_size": 32,
        "num_epochs": 10,
        "lr": 1e-4,
        "start_lr": 1e-6,
        "end_lr": 0,
        "warmup_ratio": 0.05,
        "seed": 42,

        # Model
        "max_len": 80,
        "d_model": 1024,
        "N": 8,
        "h": 8,
        "dff": 2048,
        "dropout": 0.1,

        # Path
        "tokenizer_path": "./tokenizer_files",
        "experiment_path": "./runs",

        # Device
        "device": "cuda",
        "resume_path": None,
    }