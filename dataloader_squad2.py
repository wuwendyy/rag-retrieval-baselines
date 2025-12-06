# dataloader_squad2.py
import json
from pathlib import Path
from datasets import load_dataset
from clean_utils import clean_text_with_mapping, map_position, process_answers

def process_split(split_name, output_path):
    print(f"Loading SQuAD v2 {split_name} split...")
    dataset = load_dataset("squad_v2", split=split_name)

    samples = []

    for item in dataset:
        # Clean context + build mapping
        context, position_map = clean_text_with_mapping(item["context"])
        question, _ = clean_text_with_mapping(item["question"])

        # Determine answerability
        is_impossible = len(item["answers"]["text"]) == 0

        if is_impossible:
            answers = []
            primary = {"text": "", "answer_start": -1}
        else:
            raw_answers = [
                {
                    "text": item["answers"]["text"][i],
                    "answer_start": item["answers"]["answer_start"][i]
                }
                for i in range(len(item["answers"]["text"]))
            ]
            answers = process_answers(raw_answers, position_map)
            primary = answers[0]

        samples.append({
            "id": item["id"],
            "question": question,
            "context": context,
            "answer": primary["text"],
            "answer_start": primary["answer_start"],
            "is_impossible": is_impossible,
            "answers": answers,
        })

    # Save output
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(samples)} samples → {output_path}")


if __name__ == "__main__":
    process_split("train", "/data/user_data/wendywu2/11697-hw6-wendywu2/701/rag-retrieval-baselines/data/processed/clean_squad2_train.json")
    process_split("validation", "/data/user_data/wendywu2/11697-hw6-wendywu2/701/rag-retrieval-baselines/data/processed/clean_squad2_dev.json")