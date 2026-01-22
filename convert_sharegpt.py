import json
from pathlib import Path
import argparse
import random
import shutil

def convert_sharegpt(alpaca_file: Path) -> list[dict]:
    # with open(alpaca_file, "r", encoding="utf-8") as f:
    #     data = json.load(f)
    # jsonl file
    with open(alpaca_file, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    
    output_data = []
    for item in data:
        prompt = item["instruction"]
        image = item["images"][0]
        response = item["output"]
        sharegpt_item = {
            "id": str(Path(image).stem),
            "image": image,
            "conversations": [
                {
                    "from": "human",
                    "value": prompt
                },
                {
                    "from": "gpt",
                    "value": response
                }
            ]
        }
        output_data.append(sharegpt_item)
    return output_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path)
    parser.add_argument("--output_dir", type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # decider_dataset = convert_sharegpt(args.input_dir / "mobimind_decider_train.json")
    # grounder_dataset = convert_sharegpt(args.input_dir / "mobimind_grounder_train.json")

    # sampled_dataset = random.sample(decider_dataset, 10000) + random.sample(grounder_dataset, 10000)

    e2e_dataset = convert_sharegpt(args.input_dir / "mobimind_e2e_train.jsonl")
    sampled_dataset = random.sample(e2e_dataset, 20000)


    for item in sampled_dataset:
        image_path = Path(item["image"])
        shutil.copy(str(image_path), args.output_dir)
        item["image"] = image_path.name

    with open(args.output_dir / "mobimind_calibration_20k.json", "w", encoding="utf-8") as f:
        json.dump(sampled_dataset, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()