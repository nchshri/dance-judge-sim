import yt_dlp
import os

QUERIES = [
    "old school hip hop popping dance",
    "locking dance tutorial",
    "boogaloo hip hop dance",
    "popping dance battle",
    "old school breaking dance",
    "funk dance popping locking",
    "hip hop isolation dance",
    "electric boogaloo dance",
]

OUTPUT_DIR = "data/raw"
MAX_PER_QUERY = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

def download_query(query: str):
    ydl_opts = {
        "format": "mp4/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]",
        "outtmpl": f"{OUTPUT_DIR}/%(title)s.%(ext)s",
        "max_downloads": MAX_PER_QUERY,
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
        "default_search": f"ytsearch{MAX_PER_QUERY}",
        "match_filter": yt_dlp.utils.match_filter_func("duration > 20 & duration < 300"),
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            ydl.download([f"ytsearch{MAX_PER_QUERY}:{query}"])
        except yt_dlp.utils.MaxDownloadsReached:
            pass
        except Exception as e:
            print(f"Error on query '{query}': {e}")

if __name__ == "__main__":
    for query in QUERIES:
        print(f"\nDownloading: {query}")
        download_query(query)
    
    files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith(".mp4")]
    print(f"\nDone. {len(files)} videos in {OUTPUT_DIR}/")