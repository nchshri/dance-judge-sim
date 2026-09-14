import pandas as pd

human_scores = {
    "15 LOCKING DANCE STEPS & MOVES FOR BEGINNERS TUTORIAL.mp4": 83,
    "15 Old School Hip Hop Dance Steps With Names.mp4": 100,
    "80s breakdancing on us tv.mp4": 90,
    "Blondy vs Jaja TOP 24 Popping Forever - Summer Dance Forever 2019.mp4": 97,
    "Electric Boogaloos at Breakin' Convention 2005.mp4": 69,
    "GHETTO FUNK x FREESTYLE x IN FULL SWING.mp4": 95,
    "insane robot dance.mp4": 88,
    "The Electric Boogaloos Solos.mp4": 85,
    "This is hip-hop !.mp4": 46,
}

df = pd.read_csv("data/labels.csv")
df["human_score"] = df["filename"].map(human_scores)
df.to_csv("data/labels.csv", index=False)
print(df[["filename", "overall_score", "human_score"]])