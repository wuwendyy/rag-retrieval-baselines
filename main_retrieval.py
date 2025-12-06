# main_retrieval.py
import argparse
import json
from tqdm import tqdm
import csv

from retrieval.utils import load_dataset
from retrieval.bm25 import bm25_retrieve
from retrieval.dense import dense_retrieve
from retrieval.hybrid import hybrid_retrieve
from retrieval.tfidf import tfidf_retrieve  
from evaluation.metrics import exact_match, f1_score



def is_correct_retrieval(pred, gold, f1_threshold=0.5):
    """
    Decide if retrieval is 'correct' for error analysis.

    - Exact match counts as correct.
    - Otherwise, require F1 >= f1_threshold.
    """
    if exact_match(pred, gold) == 1:
        return True
    if f1_score(pred, gold) >= f1_threshold:
        return True
    return False



def evaluate_split(samples, fn):
    """Compute EM and F1 for any subset of samples."""
    if len(samples) == 0:
        return 0.0, 0.0

    em_total = 0
    f1_total = 0

    for item in samples:
        q = item["question"]
        c = item["context"]
        gold = item["answer"]

        pred = fn(q, c)

        em_total += exact_match(pred, gold)
        f1_total += f1_score(pred, gold)

    N = len(samples)
    return em_total / N, f1_total / N


def evaluate_all(samples, method_name):
    """Compute Overall / HasAns / NoAns metrics."""

    # Choose retriever
    if method_name == "bm25":
        fn = bm25_retrieve
    elif method_name == "dense":
        fn = lambda q, c: dense_retrieve(q, c, model_name=args.model_name)
    elif method_name == "tfidf":
        fn = tfidf_retrieve
    elif method_name == "hybrid":
        fn = lambda q, c: hybrid_retrieve(q, c, model_name=args.model_name)
    else:
        raise ValueError(f"Unknown method: {method_name}")


    # Split dataset
    has_ans = [s for s in samples if not s["is_impossible"]]
    no_ans = [s for s in samples if s["is_impossible"]]

    print(f"Total samples: {len(samples)} | HasAns: {len(has_ans)} | NoAns: {len(no_ans)}")

    overall = evaluate_split(samples, fn)
    has     = evaluate_split(has_ans, fn)
    no      = evaluate_split(no_ans, fn)

    return overall, has, no, fn  # return fn for error analysis


def collect_errors_has_ans(has_ans_samples, fn, output_path):
    """
    Run retrieval on HasAns samples and save wrong predictions to a CSV file.
    """
    num_total = len(has_ans_samples)
    num_errors = 0

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        # header row
        writer.writerow([
            "id",
            "question",
            "context",
            "gold_answer",
            "retrieved_sentence",
            "has_ans",
            "em",
            "f1",
        ])
        

        for item in tqdm(has_ans_samples, desc="Collecting errors (HasAns)"):
            q = item["question"]
            c = item["context"]
            gold = item["answer"]

            pred = fn(q, c)

            if not is_correct_retrieval(pred, gold):
                record = {
                    "id": item.get("id", None),
                    "question": q,
                    "context": c,
                    "gold_answer": gold,
                    "retrieved_sentence": pred,
                    "has_ans": True,
                    "em": exact_match(pred, gold),
                    "f1": f1_score(pred, gold),
                }
                writer.writerow([
                    record["id"],
                    record["question"],
                    record["context"],
                    record["gold_answer"],
                    record["retrieved_sentence"],
                    record["has_ans"],
                    record["em"],
                    record["f1"],
                ])
                num_errors += 1

    print(f"[Error analysis] Saved {num_errors} / {num_total} HasAns errors to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        required=True,
        choices=["bm25", "dense", "tfidf", "hybrid"],
    )
    parser.add_argument("--data", default="data/processed/clean_squad2_train.json")
    parser.add_argument(
        "--error_file",
        default=None,
        help="If set, save wrong HasAns examples for this method to the given JSONL file.",
    )
    parser.add_argument(
        "--model_name",
        default="all-MiniLM-L6-v2",
        help="Dense model name for dense and hybrid retrievers."
    )
    parser.add_argument(
        "--multi_dense",
        action="store_true",
        help="Run all dense models in a predefined list."
    )
    args = parser.parse_args()

    print(f"Loading data from {args.data} ...")
    samples = load_dataset(args.data)

   
    
    if args.method in ["dense", "hybrid"] and args.multi_dense:
        model_list = [
            "distilbert-base-nli-stsb-mean-tokens",
            "all-MiniLM-L6-v2",
            "all-mpnet-base-v2",
            "BAAI/bge-base-en-v1.5"
            # "BAAI/bge-large-en-v1.5",
        ]

        for m in model_list:
            print("\n=========================================")
            print(f"Running model: {m}")
            print("=========================================")

            args.model_name = m
            overall, has, no, fn = evaluate_all(samples, args.method)

            print("\n====== RESULTS ======")
            print(f"Model: {m}")
            print("Overall: EM = {:.2f}, F1 = {:.2f}".format(*overall))
            print("HasAns:  EM = {:.2f}, F1 = {:.2f}".format(*has))
            print("NoAns:   EM = {:.2f}, F1 = {:.2f}".format(*no))
            
            if args.error_file is not None:
                out_file = args.error_file.replace(".csv", f"_{m}.csv")
                print(f"Saving error analysis to: {out_file}")
                has_ans_samples = [s for s in samples if not s["is_impossible"]]
                collect_errors_has_ans(has_ans_samples, fn, out_file)
            
        exit()
    else:
        print(f"Running retrieval baseline: {args.method}")
        overall, has, no, fn = evaluate_all(samples, args.method)

        print("\n====== RESULTS ======")
        print("Overall: EM = {:.2f}, F1 = {:.2f}".format(*overall))
        print("HasAns:  EM = {:.2f}, F1 = {:.2f}".format(*has))
        print("NoAns:   EM = {:.2f}, F1 = {:.2f}".format(*no))
    
        if args.error_file is not None:
            has_ans_samples = [s for s in samples if not s["is_impossible"]]
            collect_errors_has_ans(has_ans_samples, fn, args.error_file)
