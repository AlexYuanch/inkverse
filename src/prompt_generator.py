"""Pair each poem line with its authored scene description."""


def generate_poem_prompts(poem: dict) -> list[dict]:
    """Number by line, independently of the key order in the JSON file."""
    lines = poem["lines"]
    prompts = poem["prompts"]
    ids = [f"scene{i + 1}" for i in range(len(lines))]
    if not lines or set(prompts) != set(ids):
        raise ValueError("Each line needs one prompt, numbered scene1 through sceneN.")
    records = []
    for scene, line in zip(ids, lines, strict=True):
        prompt = prompts[scene].strip()
        if not prompt or not line.strip():
            raise ValueError(f"Empty line or prompt for {scene}")
        records.append(
            {
                "poem_id": poem["id"],
                "title": poem["title"],
                "author": poem["author"],
                "dynasty": poem.get("dynasty", ""),
                "scene_id": scene,
                "line": line,
                "prompt": prompt,
                "negative_prompt": poem.get("negative_prompt", ""),
            }
        )
    return records
