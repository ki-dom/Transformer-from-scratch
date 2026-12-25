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
        "max_len": 112,
        "d_model": 512,
        "N": 6,
        "h": 4,
        "dff": 1024,
        "dropout": 0.1,

        # Path
        "tokenizer_path": "./tokenizer_files",
        "experiment_path": "./runs",
        "resume_path": None,

        # Device
        "device": "cuda:3",

        # Test
        "test_checkpoint_path": "./runs/2026-12-24_16-40-12/checkpoint/model_epoch_9.pt",

        # Decode
        "decode_method": "greedy",  # "greedy" or "beam_search"
        "beam_size": 4,
        "length_penalty": 0.6,
    }