dataset_type = "GroundingOnline"
data_root = "data/tacos"

# TACoS video IDs such as s17-d69 map to s17-d69-cam-002.
video_root = data_root + "/raw_videos"

data = dict(
    train=dict(
        type=dataset_type,
        label_path=data_root + "/train.jsonl",
        video_root=video_root,
        min_video_len=5,
        fps=0.5,
        unit=0.1,
        group_by_video=True,
        max_queries_per_video=20,
        sampling_mode="fixed_window",
        train_window_mode="sliding_group",
        raw_sample_stride=8,
        raw_window_num_frames=5120,
        overlap_thresh=0.5,
        window_overlap_ratio=0.5,
        decode_in_dataloader=True,
        image_size=224,
        frames_per_window=4,
        loader=dict(
            batch_size=1,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            prefetch_factor=2,
        ),
    ),
    val=dict(
        type=dataset_type,
        label_path=data_root + "/val.jsonl",
        video_root=video_root,
        fps=0.5,
        unit=0.1,
        group_by_video=False,
        sampling_mode="fixed_window",
        raw_sample_stride=8,
        raw_window_num_frames=5120,
        overlap_thresh=0.5,
        window_overlap_ratio=0.5,
        decode_in_dataloader=True,
        image_size=224,
        frames_per_window=4,
        loader=dict(
            batch_size=1,
            num_workers=2,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True,
            prefetch_factor=2,
        ),
    ),
)
