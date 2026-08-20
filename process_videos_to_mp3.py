import os
import subprocess
import re
import logging
import shutil
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def is_ffmpeg_available() -> bool:
    """Check if ffmpeg is installed and available in the PATH."""
    return shutil.which("ffmpeg") is not None


def convert_videos_to_mp3(video_dir: str = "videos", audio_dir: str = "audios") -> None:
    """
    Converts mp4 videos in video_dir to mp3 audios in audio_dir.
    """
    if not is_ffmpeg_available():
        logger.error("ffmpeg not found. Please ensure ffmpeg is installed and in your PATH.")
        return

    video_path = Path(video_dir)
    audio_path = Path(audio_dir)
    
    audio_path.mkdir(parents=True, exist_ok=True)
    
    if not video_path.exists():
        logger.error(f"Video directory does not exist: {video_dir}")
        return

    # Pattern to match: [Title] Python Tutorial - Day [Number].mp4
    # We capture the title and the day number.
    # The title part might end with a hyphen and space.
    pattern = re.compile(r"(.*)Python Tutorial\s*-\s*Day\s*(\d+)\.mp4", re.IGNORECASE)

    for video_file in video_path.glob("*.mp4"):
        match = pattern.search(video_file.name)
        
        if not match:
            logger.warning(f"Skipping file with unexpected format: {video_file.name}")
            continue
            
        title = match.group(1).strip()
        # Clean up trailing hyphens or underscores from title
        title = re.sub(r'[\s\-_]+$', '', title)
        day_num = match.group(2)
        
        # Create a clean output filename: Title_DayNum.mp3
        # Replace spaces with underscores and & with 'and' for better filename compatibility
        clean_title = title.replace(" ", "_").replace("&", "and")
        output_filename = f"{clean_title}_{day_num}.mp3"
        output_file = audio_path / output_filename
        
        logger.info(f"Converting: {video_file.name} -> {output_file.name}")
        
        try:
            # Use ffmpeg to convert
            # -y overwrites output file if it exists
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(video_file), str(output_file)],
                capture_output=True,
                text=True,
                check=True
            )
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to convert {video_file.name}: {e.stderr}")
        except Exception as e:
            logger.error(f"An error occurred while converting {video_file.name}: {e}")

if __name__ == "__main__":
    convert_videos_to_mp3()
