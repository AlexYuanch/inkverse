"""Read a selection and export the same prompts used by the pipeline."""

import json
from pathlib import Path

from .prompt_generator import generate_poem_prompts

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "poems_config.json"


def load_selection(path: Path, poem_id: str | None = None) -> tuple[dict, list[dict]]:
    config = json.loads(path.read_text(encoding="utf-8"))
    poems = config["poems"]
    if not poems:
        raise ValueError("The collection is empty.")
    if poem_id is None:
        poem_id = poems[0]["id"]
    matches = [poem for poem in poems if poem["id"] == poem_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one poem with id {poem_id!r}.")
    return config, generate_poem_prompts(matches[0])


def export_dataset(scenes: list[dict], directory: Path) -> None:
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer

    directory.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(scenes)
    tokenizer = TfidfVectorizer(stop_words="english")
    analyzer = tokenizer.build_analyzer()
    if any(analyzer(prompt) for prompt in df["prompt"]):
        weights = tokenizer.fit_transform(df["prompt"])
        terms = tokenizer.get_feature_names_out()
        df["keywords"] = [
            ", ".join(terms[row.indices[row.data.argsort()[::-1][:5]]])
            for row in weights
        ]
    else:
        df["keywords"] = ""
    df.to_csv(directory / "prompts.csv", index=False, encoding="utf-8-sig")
    df.to_parquet(directory / "prompts.parquet", index=False)
    print(df[["scene_id", "line", "keywords"]].to_string(index=False))
    print(f"Saved prompts.csv and prompts.parquet in {directory}")
