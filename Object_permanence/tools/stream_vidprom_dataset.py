"""
VidProM Dataset Streamer & Extractor
Streams targeted AI-generated video samples from Hugging Face (WenhaoWang/VidProM)
without downloading the entire multi-gigabyte dataset to local storage.
"""

import os
import sys
import json
import argparse
import tarfile
import cv2
import pandas as pd
from tqdm import tqdm
from huggingface_hub import HfFileSystem

# Keywords indicating dynamic objects and occlusion scenarios
DEFAULT_KEYWORDS = [
    "ball", "sphere", "car", "vehicle", "dog", "cat",
    "walking", "running", "moving", "behind", "box", "robot"
]

def stream_and_extract_vidprom(
    num_samples: int = 20,
    output_dir: str = "data/vidprom_dataset",
    generators: list = None,
    keywords: list = None
):
    generators = generators or ["ms", "vc2"]
    keywords = keywords or DEFAULT_KEYWORDS
    
    videos_dir = os.path.join(output_dir, "videos")
    os.makedirs(videos_dir, exist_ok=True)

    print(f"\n========================================================")
    print(f" VidProM Streaming Extractor (Hugging Face Stream)")
    print(f" Target Samples: {num_samples} | Generators: {generators}")
    print(f" Output Directory: {output_dir}")
    print(f"========================================================")

    # 1. Fetch Prompt Metadata Catalog from Hugging Face
    metadata_url = "https://huggingface.co/datasets/WenhaoWang/VidProM/raw/main/example/VidProM_unique_example.csv"
    print(f"[INFO] Streaming prompt metadata catalog from Hugging Face...")
    df_prompts = pd.read_csv(metadata_url)
    print(f"[INFO] Loaded {len(df_prompts)} prompt metadata records.")

    # 2. Filter prompts containing dynamic motion / object keywords
    keyword_regex = "|".join([r"\b" + kw + r"\b" for kw in keywords])
    dynamic_mask = df_prompts['prompt'].str.contains(keyword_regex, case=False, na=False)
    filtered_prompts = df_prompts[dynamic_mask].copy()
    print(f"[INFO] Identified {len(filtered_prompts)} prompts matching dynamic keywords ({keywords[:6]}...).")

    # Map UUID -> prompt details
    prompt_lookup = {}
    for _, row in filtered_prompts.iterrows():
        matched_kws = [kw for kw in keywords if kw.lower() in str(row['prompt']).lower()]
        prompt_lookup[row['uuid']] = {
            "prompt": row['prompt'],
            "matched_keywords": matched_kws,
            "toxicity": row.get('toxicity', 0.0)
        }

    # 3. Stream Tar Archives Over HTTP via HfFileSystem
    fs = HfFileSystem()
    target_uuids = set(prompt_lookup.keys())

    tar_sources = {
        "ms": {
            "name": "ModelScope",
            "path": "datasets/WenhaoWang/VidProM/example/ms_videos_example.tar",
            "prefix": "ms-"
        },
        "vc2": {
            "name": "VideoCrafter2",
            "path": "datasets/WenhaoWang/VidProM/example/vc2_videos_example.tar",
            "prefix": "vc-"
        },
        "pika": {
            "name": "Pika",
            "path": "datasets/WenhaoWang/VidProM/example/pika_videos_example.tar",
            "prefix": "pika-"
        }
    }

    per_gen_quota = max(1, num_samples // len(generators))
    extracted_records = []
    total_extracted = 0

    for gen_key in generators:
        if gen_key not in tar_sources:
            print(f"[WARNING] Unknown generator '{gen_key}', skipping.")
            continue

        gen_info = tar_sources[gen_key]
        print(f"\n[INFO] Connecting to stream for {gen_info['name']} ({gen_info['path']})...")
        
        try:
            stream_fileobj = fs.open(gen_info['path'], "rb")
            tar_stream = tarfile.open(fileobj=stream_fileobj, mode="r|*")
        except Exception as e:
            print(f"[ERROR] Failed to open tar stream for {gen_info['name']}: {e}")
            continue

        gen_extracted = 0
        pbar = tqdm(total=per_gen_quota, desc=f"Streaming {gen_info['name']}")

        for member in tar_stream:
            if not member.isfile() or not member.name.endswith(".mp4"):
                continue

            fname = os.path.basename(member.name)
            # Extract UUID from member name (e.g. ms-0b44ae86-f90c-5e8c-8590-476d9d329397.mp4)
            raw_uuid = fname.replace(gen_info['prefix'], "").replace(".mp4", "")

            if raw_uuid in target_uuids:
                prompt_meta = prompt_lookup[raw_uuid]
                dest_filename = f"{gen_key}_{gen_extracted + 1:03d}_{raw_uuid[:8]}.mp4"
                dest_path = os.path.join(videos_dir, dest_filename)

                # Stream-extract file contents directly to disk
                member_file = tar_stream.extractfile(member)
                if member_file is not None:
                    with open(dest_path, "wb") as out_f:
                        out_f.write(member_file.read())

                    # Read video metadata using OpenCV
                    cap = cv2.VideoCapture(dest_path)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
                    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    cap.release()

                    file_size_kb = round(os.path.getsize(dest_path) / 1024.0, 1)
                    duration_sec = round(frames / fps, 2) if fps > 0 else 0.0

                    record = {
                        "video_file": dest_filename,
                        "uuid": raw_uuid,
                        "generator": gen_info['name'],
                        "generator_key": gen_key,
                        "prompt": prompt_meta["prompt"],
                        "matched_keywords": ", ".join(prompt_meta["matched_keywords"]),
                        "width": w,
                        "height": h,
                        "total_frames": frames,
                        "fps": round(fps, 2),
                        "duration_sec": duration_sec,
                        "size_kb": file_size_kb,
                        "file_path": os.path.relpath(dest_path, output_dir)
                    }
                    extracted_records.append(record)

                    gen_extracted += 1
                    total_extracted += 1
                    pbar.update(1)

                    if gen_extracted >= per_gen_quota or total_extracted >= num_samples:
                        break

        pbar.close()
        tar_stream.close()
        stream_fileobj.close()

    # 4. Save Extracted Catalog & Metadata
    if extracted_records:
        df_results = pd.DataFrame(extracted_records)
        csv_path = os.path.join(output_dir, "metadata.csv")
        df_results.to_csv(csv_path, index=False)
        print(f"\n[INFO] Saved dataset metadata catalog to: {csv_path} ({len(df_results)} records)")

        summary = {
            "dataset_source": "WenhaoWang/VidProM (NeurIPS 2024)",
            "streaming_protocol": "Hugging Face HfFileSystem (HTTP Stream Extraction)",
            "total_extracted_videos": len(extracted_records),
            "generators_represented": list(df_results['generator'].unique()),
            "total_size_mb": round(df_results['size_kb'].sum() / 1024.0, 2),
            "avg_frames_per_video": round(df_results['total_frames'].mean(), 1),
            "videos": extracted_records
        }

        json_path = os.path.join(output_dir, "dataset_summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[INFO] Saved dataset summary to: {json_path}")

        # Write clean README for the extracted dataset
        readme_path = os.path.join(output_dir, "README.md")
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(f"""# VidProM AI-Generated Video Dataset Samples

Extracted via **Hugging Face HTTP Streaming** from [`WenhaoWang/VidProM`](https://huggingface.co/datasets/WenhaoWang/VidProM) (NeurIPS 2024).

## Summary
- **Total Samples:** {len(extracted_records)} videos
- **Generators:** {", ".join(df_results['generator'].unique())}
- **Total Storage:** {round(df_results['size_kb'].sum() / 1024.0, 2)} MB
- **Filtering Criteria:** Dynamic physical motion and occlusion prompts (`{", ".join(keywords)}`)

## Files
- `videos/`: Extracted `.mp4` video files.
- `metadata.csv`: Full prompt and video property catalog.
- `dataset_summary.json`: Structured JSON catalog.
""")
        print(f"[INFO] Saved dataset README to: {readme_path}")
        print(f"\n========================================================")
        print(f" STREAMING EXTRACTION COMPLETE: {len(extracted_records)} VIDEOS SAVED")
        print(f" Location: {videos_dir}")
        print(f" Total Storage Used: {round(df_results['size_kb'].sum() / 1024.0, 2)} MB")
        print(f"========================================================\n")
    else:
        print("[WARNING] No videos were extracted.")

    return extracted_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stream and extract VidProM samples from Hugging Face.")
    parser.add_argument("--count", type=int, default=20, help="Number of video samples to extract (default: 20)")
    parser.add_argument("--output_dir", type=str, default="data/vidprom_dataset", help="Output directory for dataset")
    parser.add_argument("--generators", type=str, default="ms,vc2", help="Comma-separated generator keys (ms, vc2, pika)")
    args = parser.parse_args()

    gens = [g.strip() for g in args.generators.split(",")]
    stream_and_extract_vidprom(num_samples=args.count, output_dir=args.output_dir, generators=gens)
