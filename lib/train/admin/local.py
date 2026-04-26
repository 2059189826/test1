class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = '/root/autodl-tmp/MITracker-main'    # Base directory for saving network checkpoints.
        self.tensorboard_dir = '/root/autodl-tmp/MITracker-main/tensorboard'    # Directory for tensorboard files.
        self.mvtrack_dir = '/root/autodl-tmp/MITracker-main/data/MVTrack'
        self.got10k_dir = '/root/autodl-tmp/MITracker-main/data/got10k/train_data'
        self.got10k_val_dir = '/root/autodl-tmp/MITracker-main/data/got10k/val'
