import csv
import time


def evaluate(classify_fn, test_path="data/test_set.csv", delay=0, label="model"):
    """classify_fn(feedback) -> {"theme": ..., "sentiment": ...}"""
    total = 0
    failed, rows_out = [], []

    with open(test_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            total += 1
            rid = row["respondent_id"]
            # truth_theme = row["truth_theme"].lower()
            # truth_sent = row["truth_sentiment"].lower()

            try:
                pred = classify_fn(row["feedback"])
            except Exception as e:
                failed.append((rid, str(e)))
                print(f"FAILED {rid}: {e}")
                continue

            # ok_theme = pred["theme"] == truth_theme
            # ok_sent = pred["sentiment"] == truth_sent
            # correct_theme += ok_theme
            # correct_sentiment += ok_sent
            # correct_combined += ok_theme and ok_sent

            rows_out.append({
                "respondent_id": rid, 
                "age_group": row.get("age_group"),
                "feedback": row["feedback"],
                "pred_theme": pred["theme"], 
                "pred_sentiment": pred["sentiment"],
            })
            # if not (ok_theme and ok_sent):
            #     wrong.append(rows_out[-1])

            print(f"Processed: {rid}")
            if delay:
                time.sleep(delay)

    if total == 0:
        print("No rows found in", test_path)
        return

    # print(f"\n===== {label.upper()} RESULTS =====")
    # print(f"Total: {total} | Failed API calls: {len(failed)}")
    # print(f"Theme:     {correct_theme}/{total} = {correct_theme / total:.1%}")
    # print(f"Sentiment: {correct_sentiment}/{total} = {correct_sentiment / total:.1%}")
    # print(f"Combined:  {correct_combined}/{total} = {correct_combined / total:.1%}")

    # print("\n===== WRONG PREDICTIONS =====")
    # for w in wrong:
    #     print(f"\n{w['respondent_id']}: {w['feedback']}")
    #     print(f"  theme:     {w['pred_theme']} (actual {w['truth_theme']})")
    #     print(f"  sentiment: {w['pred_sentiment']} (actual {w['truth_sentiment']})")

    # error analysis ku use aagum (results*.csv gitignore la irukku)
    if rows_out:
        with open(f"data/classified_test_set.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows_out[0].keys())
            writer.writeheader()
            writer.writerows(rows_out)
            print(f"Results written to classified_test_set.csv")

# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# import csv
# import time


# def evaluate(classify_fn, test_path="data/test_set.csv", delay=0, label="model"):
#     """classify_fn(feedback) -> {"theme": ..., "sentiment": ...}"""
#     total = correct_theme = correct_sentiment = correct_combined = 0
#     wrong, failed, rows_out = [], [], []

#     with open(test_path, "r", encoding="utf-8-sig") as f:
#         for row in csv.DictReader(f):
#             total += 1
#             rid = row["respondent_id"]
#             truth_theme = row["truth_theme"].lower()
#             truth_sent = row["truth_sentiment"].lower()

#             try:
#                 pred = classify_fn(row["feedback"])
#             except Exception as e:
#                 failed.append((rid, str(e)))
#                 print(f"FAILED {rid}: {e}")
#                 continue

#             ok_theme = pred["theme"] == truth_theme
#             ok_sent = pred["sentiment"] == truth_sent
#             correct_theme += ok_theme
#             correct_sentiment += ok_sent
#             correct_combined += ok_theme and ok_sent

#             rows_out.append({
#                 "respondent_id": rid, "feedback": row["feedback"],
#                 "pred_theme": pred["theme"], "truth_theme": truth_theme,
#                 "pred_sentiment": pred["sentiment"], "truth_sentiment": truth_sent,
#             })
#             if not (ok_theme and ok_sent):
#                 wrong.append(rows_out[-1])

#             print(f"Processed: {rid}")
#             if delay:
#                 time.sleep(delay)

#     if total == 0:
#         print("No rows found in", test_path)
#         return

#     print(f"\n===== {label.upper()} RESULTS =====")
#     print(f"Total: {total} | Failed API calls: {len(failed)}")
#     print(f"Theme:     {correct_theme}/{total} = {correct_theme / total:.1%}")
#     print(f"Sentiment: {correct_sentiment}/{total} = {correct_sentiment / total:.1%}")
#     print(f"Combined:  {correct_combined}/{total} = {correct_combined / total:.1%}")

#     print("\n===== WRONG PREDICTIONS =====")
#     for w in wrong:
#         print(f"\n{w['respondent_id']}: {w['feedback']}")
#         print(f"  theme:     {w['pred_theme']} (actual {w['truth_theme']})")
#         print(f"  sentiment: {w['pred_sentiment']} (actual {w['truth_sentiment']})")

#     # error analysis ku use aagum (results*.csv gitignore la irukku)
#     if rows_out:
#         with open(f"results_{label}.csv", "w", newline="", encoding="utf-8") as f:
#             writer = csv.DictWriter(f, fieldnames=rows_out[0].keys())
#             writer.writeheader()
#             writer.writerows(rows_out)