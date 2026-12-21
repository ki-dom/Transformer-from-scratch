def get_config():
    return {
        "batch_size": 8,
        "num_epochs": 10,
        "lr": 1e-5,
        "start_lr": 1e-6,
        "end_lr": 0,
        "warmup_ratio": 0.05,
        "seed": 42,
        "max_len": 150,
        "d_model": 512,
        "tokenizer_path": "./tokenizer_files",
        "experiment_path": "./runs",
        "device": "cuda",
        "resume_path": None,
    }