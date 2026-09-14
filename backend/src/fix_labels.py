import pandas as pd

data = {
    "filename": [
        "15 LOCKING DANCE STEPS & MOVES FOR BEGINNERS TUTORIAL.mp4",
        "15 Old School Hip Hop Dance Steps With Names.mp4",
        "80s breakdancing on us tv.mp4",
        "Blondy vs Jaja TOP 24 Popping Forever - Summer Dance Forever 2019.mp4",
        "Electric Boogaloos at Breakin' Convention 2005.mp4",
        "GHETTO FUNK x FREESTYLE x IN FULL SWING.mp4",
        "insane robot dance.mp4",
        "The Electric Boogaloos Solos.mp4",
        "This is hip-hop !.mp4",
    ],
    "tempo_bpm": [109.957, 77.134, 63.024, 63.802, 54.978, 123.047, 90.666, 63.024, 101.333],
    "bounce_score": [81.7, 50.7, 100.0, 100.0, 100.0, 40.8, 77.1, 100.0, 100.0],
    "lock_score": [34.0, 32.0, 100.0, 69.3, 13.5, 16.6, 37.9, 100.0, 45.2],
    "bounce_std": [0.049, 0.0304, 0.2298, 0.0885, 0.1068, 0.0245, 0.0463, 0.0605, 0.2169],
    "beats_analyzed": [413, 77, 221, 219, 20, 460, 149, 75, 296],
    "overall_score": [67.4, 45.1, 100.0, 90.8, 74.0, 33.5, 65.3, 100.0, 83.6],
    "human_score": [83, 100, 90, 97, 69, 95, 88, 85, 46],
}

df = pd.DataFrame(data)
df.to_csv("data/labels.csv", index=False)
print(df[["filename", "overall_score", "human_score"]])
print(f"\n{len(df)} clean rows saved")