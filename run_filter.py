from fp_filter import build_reference_space, evaluate_predictions

# Step 1: Load reference TP space
tp_df, tp_embeddings, model = build_reference_space("tp_reference.csv")

# Step 2: Evaluate new predictions
results = evaluate_predictions("new_predictions.csv", tp_embeddings, model, method="centroid", threshold=0.7)

# Step 3: Print & Save results
print(results[["Entity Name", "Value", "Confidence", "SimilarityScore", "Decision"]])
results.to_csv("filtered_predictions.csv", index=False)
print("\n✅ Filtering complete! Results saved in filtered_predictions.csv")

