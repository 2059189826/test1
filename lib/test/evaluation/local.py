from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    settings.gmtd_dir = '/root/autodl-tmp/MITracker-main/data/GMTD'
    settings.got10k_path = '/root/autodl-tmp/MITracker-main/data/got10k'
    settings.mvtrack_dir = '/root/autodl-tmp/MITracker-main/data/MVTrack'
    settings.prj_dir = '/root/autodl-tmp/MITracker-main'
    settings.result_plot_path = '/root/autodl-tmp/MITracker-main/output/result_plots'
    settings.results_path = '/root/autodl-tmp/MITracker-main/output/tracking_results'    # Where to store tracking results
    settings.save_dir = '/root/autodl-tmp/MITracker-main/output'
    settings.segmentation_path = '/root/autodl-tmp/MITracker-main/output/segmentation_results'

    return settings

